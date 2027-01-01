use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use mllm_core::metal::MetalContext;
use mllm_model::{LayerShardSpec, MetalKvCache, MetalTransformerModel, ModelConfig, TimeInfo};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

const WIRE_MAGIC: [u8; 4] = *b"MLCL";
const DISCOVERY_PORT: u16 = 45678;

const OP_HELLO: u8 = 1;
const OP_HELLO_ACK: u8 = 2;
const OP_LOAD_SHARD: u8 = 3;
const OP_OK: u8 = 4;
const OP_FORWARD_HIDDEN: u8 = 5;
const OP_FORWARD_TOKEN: u8 = 6;
const OP_FORWARD_LOGITS: u8 = 7;
const OP_RESET_KV: u8 = 8;
const OP_ERR: u8 = 255;

const FLAG_GREEDY_ARGMAX: u8 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeInfo {
    pub hostname: String,
    pub gpu_name: String,
    pub working_set_gb: f64,
    pub tcp_port: u16,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LoadShardReq {
    model_path: String,
    start_layer: usize,
    end_layer: usize,
    has_head: bool,
    max_seq_len: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiscoveryBeacon {
    magic: String,
    hostname: String,
    gpu_name: String,
    working_set_gb: f64,
    tcp_port: u16,
}

/// Writes a framed binary message: `[magic:4][op:1][flags:1][seq_len:4][payload_len:4][rsv:2][payload]`.
fn write_frame<W: Write>(
    w: &mut W,
    op: u8,
    flags: u8,
    seq_len: u32,
    payload: &[u8],
) -> std::io::Result<()> {
    let mut hdr = [0u8; 16];
    hdr[0..4].copy_from_slice(&WIRE_MAGIC);
    hdr[4] = op;
    hdr[5] = flags;
    hdr[6..10].copy_from_slice(&seq_len.to_le_bytes());
    hdr[10..14].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    w.write_all(&hdr)?;
    if !payload.is_empty() {
        w.write_all(payload)?;
    }
    w.flush()
}

/// Reads a framed binary message.
fn read_frame<R: Read>(r: &mut R) -> std::io::Result<(u8, u8, u32, Vec<u8>)> {
    let mut hdr = [0u8; 16];
    r.read_exact(&mut hdr)?;
    if hdr[0..4] != WIRE_MAGIC {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid cluster wire magic",
        ));
    }
    let op = hdr[4];
    let flags = hdr[5];
    let seq_len = u32::from_le_bytes(hdr[6..10].try_into().unwrap());
    let payload_len = u32::from_le_bytes(hdr[10..14].try_into().unwrap()) as usize;
    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        r.read_exact(&mut payload)?;
    }
    Ok((op, flags, seq_len, payload))
}

fn u16_slice_as_bytes(s: &[u16]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn bytes_to_u16_vec(b: &[u8]) -> Vec<u16> {
    let mut out = Vec::with_capacity(b.len() / 2);
    for chunk in b.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
    }
    out
}

fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(b.len() / 4);
    for chunk in b.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    out
}

/// Partitions `total_layers` proportionally across nodes by available unified GPU memory.
/// Every node receives at least 1 layer when `total_layers >= node_mem_gbs.len()`.
pub fn plan_layer_splits(total_layers: usize, node_mem_gbs: &[f64]) -> Vec<(usize, usize)> {
    let n = node_mem_gbs.len();
    assert!(n >= 1, "cluster requires at least 1 node");
    if n == 1 {
        return vec![(0, total_layers)];
    }
    let total_mem: f64 = node_mem_gbs.iter().map(|&m| m.max(0.1)).sum();
    let mut counts = vec![0usize; n];
    let mut assigned = 0usize;
    for i in 0..n {
        let share = ((node_mem_gbs[i].max(0.1) / total_mem) * (total_layers as f64)).round() as usize;
        let c = share.max(1).min(total_layers.saturating_sub(assigned + (n - 1 - i)));
        counts[i] = c;
        assigned += c;
    }
    // Give any remainder to the highest-memory node.
    if assigned < total_layers {
        let max_idx = node_mem_gbs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0);
        counts[max_idx] += total_layers - assigned;
    }
    let mut ranges = Vec::with_capacity(n);
    let mut cursor = 0usize;
    for c in counts {
        ranges.push((cursor, cursor + c));
        cursor += c;
    }
    ranges
}

fn local_hostname() -> String {
    std::env::var("HOSTNAME")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| {
            Command::new("scutil")
                .args(["--get", "LocalHostName"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| "apple-mac".to_owned())
}

fn spawn_bonjour_advertiser(port: u16, name: &str) -> Option<Child> {
    Command::new("dns-sd")
        .args(["-R", name, "_mllm-worker._tcp", "local.", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .ok()
}

/// Auto-discovers `mllm worker` peers on Thunderbolt Bridge / LAN via UDP beacon (`45678`).
pub fn discover_peers(timeout_ms: u64) -> Vec<String> {
    let Ok(sock) = UdpSocket::bind(("0.0.0.0", DISCOVERY_PORT)) else {
        return Vec::new();
    };
    let _ = sock.set_read_timeout(Some(Duration::from_millis(100)));
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut found: BTreeMap<String, DiscoveryBeacon> = BTreeMap::new();
    let mut buf = [0u8; 2048];
    while Instant::now() < deadline {
        if let Ok((n, src)) = sock.recv_from(&mut buf)
            && let Ok(beacon) = serde_json::from_slice::<DiscoveryBeacon>(&buf[..n])
            && beacon.magic == "MLLM_WORKER_V1"
        {
            let addr = format!("{}:{}", src.ip(), beacon.tcp_port);
            found.entry(addr).or_insert(beacon);
        }
    }
    found.into_keys().collect()
}

/// Runs a secondary Mac worker node (`mllm worker --port 9001`).
/// Advertises itself via Bonjour (`_mllm-worker._tcp`) + UDP beacon and executes its assigned
/// transformer layer shard on Metal.
pub fn run_worker(port: u16) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = MetalContext::new()?;
    let info = NodeInfo {
        hostname: local_hostname(),
        gpu_name: ctx.device_name(),
        working_set_gb: ctx.recommended_max_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        tcp_port: port,
    };
    drop(ctx);

    let listener = TcpListener::bind(("0.0.0.0", port))?;
    let _bonjour = spawn_bonjour_advertiser(port, &format!("mllm-{}", info.hostname));

    // Background UDP LAN/Thunderbolt discovery beacon
    let beacon_info = info.clone();
    std::thread::spawn(move || {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0") {
            let _ = sock.set_broadcast(true);
            let payload = serde_json::to_vec(&DiscoveryBeacon {
                magic: "MLLM_WORKER_V1".to_owned(),
                hostname: beacon_info.hostname,
                gpu_name: beacon_info.gpu_name,
                working_set_gb: beacon_info.working_set_gb,
                tcp_port: beacon_info.tcp_port,
            })
            .unwrap_or_default();
            let bcast: SocketAddr = format!("255.255.255.255:{DISCOVERY_PORT}").parse().unwrap();
            loop {
                let _ = sock.send_to(&payload, bcast);
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    });

    eprintln!(
        "[mllm-worker] listening on 0.0.0.0:{port} | host={} | GPU={} ({:.1} GB working set) | Bonjour=_mllm-worker._tcp",
        info.hostname, info.gpu_name, info.working_set_gb
    );

    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[mllm-worker] accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let peer = stream
            .peer_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| "unknown".into());
        eprintln!("[mllm-worker] coordinator connected from {peer}");

        let mut model: Option<MetalTransformerModel> = None;
        let mut kv_cache: Option<MetalKvCache> = None;
        let mut has_head = false;

        loop {
            let (op, flags, seq_len, payload) = match read_frame(&mut stream) {
                Ok(f) => f,
                Err(_) => {
                    eprintln!("[mllm-worker] coordinator {peer} disconnected");
                    break;
                }
            };
            match op {
                OP_HELLO => {
                    let ack = serde_json::to_vec(&info)?;
                    write_frame(&mut stream, OP_HELLO_ACK, 0, 0, &ack)?;
                }
                OP_LOAD_SHARD => {
                    let req: LoadShardReq = match serde_json::from_slice(&payload) {
                        Ok(r) => r,
                        Err(e) => {
                            let _ = write_frame(&mut stream, OP_ERR, 0, 0, e.to_string().as_bytes());
                            continue;
                        }
                    };
                    let t0 = Instant::now();
                    let spec = LayerShardSpec {
                        start_layer: req.start_layer,
                        end_layer: req.end_layer,
                        has_embed: false,
                        has_head: req.has_head,
                    };
                    match MetalTransformerModel::load_from_dir_sharded(
                        Path::new(&req.model_path),
                        Some(spec),
                    ) {
                        Ok(m) => {
                            match m.create_kv_cache(req.max_seq_len) {
                                Ok(kv) => {
                                    eprintln!(
                                        "[mllm-worker] loaded shard layers {}..{} (head={}) | {:.1} MB active weights in {:.1} ms",
                                        req.start_layer,
                                        req.end_layer,
                                        req.has_head,
                                        m.active_weight_bytes() as f64 / (1024.0 * 1024.0),
                                        t0.elapsed().as_secs_f64() * 1000.0
                                    );
                                    model = Some(m);
                                    kv_cache = Some(kv);
                                    has_head = req.has_head;
                                    write_frame(&mut stream, OP_OK, 0, 0, &[])?;
                                }
                                Err(e) => {
                                    write_frame(&mut stream, OP_ERR, 0, 0, e.to_string().as_bytes())?;
                                }
                            }
                        }
                        Err(e) => {
                            write_frame(&mut stream, OP_ERR, 0, 0, e.to_string().as_bytes())?;
                        }
                    }
                }
                OP_RESET_KV => {
                    if let Some(kv) = kv_cache.as_mut() {
                        kv.reset();
                    }
                    write_frame(&mut stream, OP_OK, 0, 0, &[])?;
                }
                OP_FORWARD_HIDDEN => {
                    let (Some(m), Some(kv)) = (model.as_mut(), kv_cache.as_mut()) else {
                        write_frame(&mut stream, OP_ERR, 0, 0, b"shard not loaded")?;
                        continue;
                    };
                    let hidden_in = bytes_to_u16_vec(&payload);
                    let sl = seq_len as usize;
                    if has_head {
                        let greedy = (flags & FLAG_GREEDY_ARGMAX) != 0;
                        match m.forward_stage_head(&hidden_in, sl, kv, greedy) {
                            Ok((Some(tok), _)) => {
                                write_frame(
                                    &mut stream,
                                    OP_FORWARD_TOKEN,
                                    0,
                                    1,
                                    &tok.to_le_bytes(),
                                )?;
                            }
                            Ok((None, logits)) => {
                                write_frame(
                                    &mut stream,
                                    OP_FORWARD_LOGITS,
                                    0,
                                    1,
                                    f32_slice_as_bytes(&logits),
                                )?;
                            }
                            Err(e) => {
                                write_frame(&mut stream, OP_ERR, 0, 0, e.to_string().as_bytes())?;
                            }
                        }
                    } else {
                        match m.forward_stage_middle(&hidden_in, sl, kv) {
                            Ok(hidden_out) => {
                                write_frame(
                                    &mut stream,
                                    OP_FORWARD_HIDDEN,
                                    0,
                                    seq_len,
                                    u16_slice_as_bytes(&hidden_out),
                                )?;
                            }
                            Err(e) => {
                                write_frame(&mut stream, OP_ERR, 0, 0, e.to_string().as_bytes())?;
                            }
                        }
                    }
                }
                other => {
                    write_frame(
                        &mut stream,
                        OP_ERR,
                        0,
                        0,
                        format!("unknown opcode {other}").as_bytes(),
                    )?;
                }
            }
        }
    }
    Ok(())
}

struct PeerConn {
    addr: String,
    info: NodeInfo,
    stream: TcpStream,
    layer_range: (usize, usize),
}

/// Multi-Mac pipeline-parallel coordinator (Rank 0 + N-1 TCP worker Macs).
pub struct ClusterPipeline {
    pub local_model: MetalTransformerModel,
    local_kv: MetalKvCache,
    local_range: (usize, usize),
    peers: Vec<PeerConn>,
}

impl ClusterPipeline {
    pub fn connect(
        model_path: &Path,
        peer_addrs: &[String],
        max_seq_len: usize,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        if peer_addrs.is_empty() {
            return Err("cluster mode requires at least 1 peer (run `mllm worker` on another Mac or pass --peers host:port)".into());
        }
        let cfg = ModelConfig::from_dir(model_path)?;
        let local_ctx = MetalContext::new()?;
        let local_gpu = local_ctx.device_name();
        let local_mem_gb =
            local_ctx.recommended_max_working_set_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        drop(local_ctx);

        let mut peer_conns: Vec<(String, NodeInfo, TcpStream)> = Vec::with_capacity(peer_addrs.len());
        let mut mem_gbs = vec![local_mem_gb];
        for addr in peer_addrs {
            let mut stream = TcpStream::connect(addr)
                .map_err(|e| format!("failed to connect to cluster peer {addr}: {e}"))?;
            stream.set_nodelay(true)?;
            write_frame(&mut stream, OP_HELLO, 0, 0, &[])?;
            let (op, _, _, payload) = read_frame(&mut stream)?;
            if op != OP_HELLO_ACK {
                return Err(format!("peer {addr} failed handshake (op={op})").into());
            }
            let info: NodeInfo = serde_json::from_slice(&payload)?;
            mem_gbs.push(info.working_set_gb);
            peer_conns.push((addr.clone(), info, stream));
        }

        let splits = plan_layer_splits(cfg.num_hidden_layers, &mem_gbs);
        let local_range = splits[0];
        let model_path_str = std::fs::canonicalize(model_path)
            .unwrap_or_else(|_| PathBuf::from(model_path))
            .to_string_lossy()
            .into_owned();

        // Instruct peers to load their shards in parallel while Rank 0 loads its local shard!
        let mut peers = Vec::with_capacity(peer_conns.len());
        for (idx, (addr, info, mut stream)) in peer_conns.into_iter().enumerate() {
            let range = splits[idx + 1];
            let is_last = idx + 1 == splits.len() - 1;
            let req = LoadShardReq {
                model_path: model_path_str.clone(),
                start_layer: range.0,
                end_layer: range.1,
                has_head: is_last,
                max_seq_len,
            };
            write_frame(&mut stream, OP_LOAD_SHARD, 0, 0, &serde_json::to_vec(&req)?)?;
            peers.push(PeerConn {
                addr,
                info,
                stream,
                layer_range: range,
            });
        }

        let local_spec = LayerShardSpec {
            start_layer: local_range.0,
            end_layer: local_range.1,
            has_embed: true,
            has_head: false,
        };
        let local_model = MetalTransformerModel::load_from_dir_sharded(model_path, Some(local_spec))?;
        let local_kv = local_model.create_kv_cache(max_seq_len)?;

        // Wait for all peers to confirm shard load
        for peer in &mut peers {
            let (op, _, _, payload) = read_frame(&mut peer.stream)?;
            if op != OP_OK {
                let msg = String::from_utf8_lossy(&payload);
                return Err(format!("peer {} failed to load shard: {msg}", peer.addr).into());
            }
        }

        eprintln!(
            "[mllm-cluster] ready: Rank 0 ({local_gpu}, {:.1} GB) layers {}..{} ({:.1} MB)",
            local_mem_gb,
            local_range.0,
            local_range.1,
            local_model.active_weight_bytes() as f64 / (1024.0 * 1024.0)
        );
        for (i, p) in peers.iter().enumerate() {
            eprintln!(
                "[mllm-cluster]        Rank {} ({} @ {}, {:.1} GB) layers {}..{}",
                i + 1,
                p.info.gpu_name,
                p.addr,
                p.info.working_set_gb,
                p.layer_range.0,
                p.layer_range.1
            );
        }

        Ok(Self {
            local_model,
            local_kv,
            local_range,
            peers,
        })
    }

    pub fn summary(&self) -> String {
        let mut parts = vec![format!(
            "rank0({}..{})",
            self.local_range.0, self.local_range.1
        )];
        for (i, p) in self.peers.iter().enumerate() {
            parts.push(format!(
                "rank{}[{}]({}..{})",
                i + 1,
                p.addr,
                p.layer_range.0,
                p.layer_range.1
            ));
        }
        parts.join(" -> ")
    }

    pub fn node_count(&self) -> usize {
        1 + self.peers.len()
    }

    pub fn topology_json(&self) -> serde_json::Value {
        let mut nodes = vec![serde_json::json!({
            "rank": 0,
            "role": "coordinator",
            "layers": [self.local_range.0, self.local_range.1],
        })];
        for (i, p) in self.peers.iter().enumerate() {
            nodes.push(serde_json::json!({
                "rank": i + 1,
                "role": "worker",
                "addr": p.addr,
                "hostname": p.info.hostname,
                "gpu": p.info.gpu_name,
                "working_set_gb": p.info.working_set_gb,
                "layers": [p.layer_range.0, p.layer_range.1],
            }));
        }
        serde_json::json!({
            "node_count": 1 + self.peers.len(),
            "nodes": nodes,
        })
    }

    fn reset_all_kv(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.local_kv.reset();
        for p in &mut self.peers {
            write_frame(&mut p.stream, OP_RESET_KV, 0, 0, &[])?;
            let (op, _, _, payload) = read_frame(&mut p.stream)?;
            if op != OP_OK {
                return Err(format!(
                    "peer {} reset_kv failed: {}",
                    p.addr,
                    String::from_utf8_lossy(&payload)
                )
                .into());
            }
        }
        Ok(())
    }

    fn step_tokens(
        &mut self,
        tokens: &[u32],
        greedy_argmax: bool,
    ) -> Result<(Option<u32>, Vec<f32>), Box<dyn std::error::Error>> {
        let mut hidden = self
            .local_model
            .forward_stage_embed(tokens, &mut self.local_kv)?;
        let seq_len = tokens.len() as u32;
        let last_idx = self.peers.len() - 1;

        for (i, peer) in self.peers.iter_mut().enumerate() {
            let is_last = i == last_idx;
            let flags = if is_last && greedy_argmax {
                FLAG_GREEDY_ARGMAX
            } else {
                0
            };
            write_frame(
                &mut peer.stream,
                OP_FORWARD_HIDDEN,
                flags,
                seq_len,
                u16_slice_as_bytes(&hidden),
            )?;
            let (op, _, _, payload) = read_frame(&mut peer.stream)?;
            match op {
                OP_FORWARD_HIDDEN => {
                    hidden = bytes_to_u16_vec(&payload);
                }
                OP_FORWARD_TOKEN => {
                    let tok = u32::from_le_bytes(payload[0..4].try_into()?);
                    return Ok((Some(tok), Vec::new()));
                }
                OP_FORWARD_LOGITS => {
                    return Ok((None, bytes_to_f32_vec(&payload)));
                }
                OP_ERR => {
                    return Err(format!(
                        "peer {} forward error: {}",
                        peer.addr,
                        String::from_utf8_lossy(&payload)
                    )
                    .into());
                }
                other => {
                    return Err(format!("unexpected cluster reply opcode {other}").into());
                }
            }
        }
        Err("cluster pipeline ended without head rank output".into())
    }

    /// Runs pipeline-parallel generation across all connected Macs, streaming each token via `on_token`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        eos_ids: &[u32],
        mut on_token: F,
    ) -> Result<TimeInfo, Box<dyn std::error::Error>>
    where
        F: FnMut(u32) -> bool,
    {
        self.reset_all_kv()?;
        let greedy = temperature <= 0.0;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);

        let t_pre = Instant::now();
        let chunk_size = 512usize;
        let mut offset = 0usize;
        let mut first_tok = 0u32;
        while offset < prompt_tokens.len() {
            let end = (offset + chunk_size).min(prompt_tokens.len());
            let is_last = end == prompt_tokens.len();
            let (tok_opt, logits) = self.step_tokens(&prompt_tokens[offset..end], greedy && is_last)?;
            if is_last {
                first_tok = tok_opt.unwrap_or_else(|| {
                    mllm_core::cpu_ops::sample_token(&logits, temperature, top_p, &mut rng)
                });
            }
            offset = end;
        }
        let prompt_sec = t_pre.elapsed().as_secs_f64();

        let t_dec = Instant::now();
        let mut generated = 0usize;
        let mut cur_tok = first_tok;
        while generated < max_new_tokens {
            if eos_ids.contains(&cur_tok) {
                break;
            }
            generated += 1;
            if !on_token(cur_tok) || generated >= max_new_tokens {
                break;
            }
            let (tok_opt, logits) = self.step_tokens(&[cur_tok], greedy)?;
            cur_tok = tok_opt.unwrap_or_else(|| {
                mllm_core::cpu_ops::sample_token(&logits, temperature, top_p, &mut rng)
            });
        }
        let decode_sec = t_dec.elapsed().as_secs_f64();
        let decode_steps = generated.saturating_sub(1);

        Ok(TimeInfo {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens: 0,
            prompt_ms: prompt_sec * 1000.0,
            prefill_tok_per_sec: if prompt_sec > 0.0 {
                prompt_tokens.len() as f64 / prompt_sec
            } else {
                0.0
            },
            completion_tokens: generated,
            decode_ms: decode_sec * 1000.0,
            decode_tok_per_sec: if decode_sec > 0.0 && decode_steps > 0 {
                decode_steps as f64 / decode_sec
            } else {
                0.0
            },
            effective_bandwidth_gbps: 0.0,
            speculative_acceptance_rate: None,
            speculative_proposed: 0,
            speculative_accepted: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_plan_layer_splits_proportional() {
        // 64 GB Mac + 32 GB Mac on 36-layer model -> 24 + 12
        let splits = plan_layer_splits(36, &[64.0, 32.0]);
        assert_eq!(splits, vec![(0, 24), (24, 36)]);

        // 2 equal Macs -> 18 + 18
        let equal = plan_layer_splits(36, &[48.0, 48.0]);
        assert_eq!(equal, vec![(0, 18), (18, 36)]);

        // 3 Macs on 36 layers -> contiguous full coverage
        let tri = plan_layer_splits(36, &[64.0, 32.0, 32.0]);
        assert_eq!(tri[0].0, 0);
        assert_eq!(tri.last().unwrap().1, 36);
        assert_eq!(tri[0].1, tri[1].0);
        assert_eq!(tri[1].1, tri[2].0);
    }

    #[test]
    fn test_wire_frame_roundtrip() {
        let mut buf = Vec::new();
        let data = vec![1u16, 2, 3, 4];
        write_frame(&mut buf, OP_FORWARD_HIDDEN, FLAG_GREEDY_ARGMAX, 1, u16_slice_as_bytes(&data))
            .unwrap();
        let mut cur = Cursor::new(buf);
        let (op, flags, seq_len, payload) = read_frame(&mut cur).unwrap();
        assert_eq!(op, OP_FORWARD_HIDDEN);
        assert_eq!(flags, FLAG_GREEDY_ARGMAX);
        assert_eq!(seq_len, 1);
        assert_eq!(bytes_to_u16_vec(&payload), data);
    }
}
