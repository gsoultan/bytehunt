//! Times bytehunt against the memchr crate and the plain loops it replaces.
//!
//! Each case runs the three in turn, many short rounds each, and reports the
//! fastest round of each: other work on the machine only ever adds time.

use std::hint::black_box;
use std::time::Instant;

const ROUNDS: usize = 60;

/// Nanoseconds per call of `f` in one round of about 200 us.
fn round(f: &mut dyn FnMut(), calls: u32) -> f64 {
    let t = Instant::now();
    for _ in 0..calls {
        f();
    }
    t.elapsed().as_nanos() as f64 / f64::from(calls)
}

/// Times `fs` and prints a row; `bytes` is what one call scans.
fn case(name: &str, bytes: usize, fs: [&mut dyn FnMut(); 3]) {
    let mut runs = fs.map(|f| {
        let one = round(f, 20).max(0.5);
        (f, ((200_000.0 / one) as u32).clamp(1, 200_000), f64::MAX)
    });
    for _ in 0..ROUNDS {
        for (f, calls, best) in &mut runs {
            *best = best.min(round(*f, *calls));
        }
    }
    let [ours, memchr, plain] = runs.map(|r| r.2);
    println!(
        "| {name} | {ours:.1} | {memchr:.1} | {plain:.1} | {:.2}x | {:.1}x | {:.1} |",
        memchr / ours,
        plain / ours,
        bytes as f64 / ours
    );
}

fn naive(h: &[u8], n: &[u8]) -> Option<usize> {
    h.windows(n.len()).position(|w| w == n)
}

/// Runs a search over each haystack in turn.
fn each<'a, R>(hays: &'a [Vec<u8>], f: impl Fn(&'a [u8]) -> R) -> impl FnMut() {
    move || {
        for h in hays {
            black_box(f(black_box(h)));
        }
    }
}

fn log_lines(n: usize) -> Vec<Vec<u8>> {
    let verbs = ["GET", "POST", "PUT", "DELETE"];
    let paths = ["/api/v1/users", "/api/v1/orders/recent", "/healthz", "/static/js/app.min.js"];
    let mut x = 1u64;
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (x >> 33) as usize;
            format!(
                "2026-12-21T22:{:02}:{:02}Z INFO http request method={} path={} status={} bytes={} duration_ms={} client=10.0.{}.{}",
                i / 60 % 60, i % 60, verbs[r % 4], paths[r / 4 % 4], [200, 200, 201, 404][r / 16 % 4], r % 50_000, r % 900, r % 256, r / 256 % 256
            )
            .into_bytes()
        })
        .collect()
}

fn substring(name: &str, hays: &[Vec<u8>], needle: &[u8]) {
    let ours = bytehunt::Finder::new(needle);
    let theirs = memchr::memmem::Finder::new(needle);
    let bytes = hays.iter().map(Vec::len).sum();
    case(
        name,
        bytes,
        [
            &mut each(hays, |h| ours.find(h)),
            &mut each(hays, |h| theirs.find(h)),
            &mut each(hays, |h| naive(h, needle)),
        ],
    );
}

/// Finds every match in `hay`, as a filter over many lines at once does.
fn all<'a>(hay: &'a [u8], find: impl Fn(&'a [u8]) -> Option<usize>) -> usize {
    let (mut at, mut count) = (0, 0);
    while let Some(p) = find(&hay[at..]) {
        at += p + 1;
        count += 1;
    }
    count
}

fn every(name: &str, hays: &[Vec<u8>], needle: &[u8]) {
    let ours = bytehunt::Finder::new(needle);
    let theirs = memchr::memmem::Finder::new(needle);
    let bytes = hays.iter().map(Vec::len).sum();
    case(
        name,
        bytes,
        [
            &mut each(hays, |h| all(h, |h| ours.find(h))),
            &mut each(hays, |h| all(h, |h| theirs.find(h))),
            &mut each(hays, |h| all(h, |h| naive(h, needle))),
        ],
    );
}

fn byte(name: &str, hays: &[Vec<u8>], b: u8) {
    let bytes = hays.iter().map(Vec::len).sum();
    case(
        name,
        bytes,
        [
            &mut each(hays, |h| bytehunt::find_byte(h, b)),
            &mut each(hays, |h| memchr::memchr(b, h)),
            &mut each(hays, |h| h.iter().position(|&x| x == b)),
        ],
    );
}

fn array<const N: usize>(name: &str, hays: &[Vec<u8>], needle: &'static [u8; N]) {
    let theirs = memchr::memmem::Finder::new(needle);
    let bytes = hays.iter().map(Vec::len).sum();
    case(
        name,
        bytes,
        [
            &mut each(hays, |h| bytehunt::find_array(h, needle)),
            &mut each(hays, |h| theirs.find(h)),
            &mut each(hays, |h| h.windows(N).position(|w| w == needle)),
        ],
    );
}

fn main() {
    println!("| case | bytehunt ns | memchr ns | plain ns | vs memchr | vs plain | GB/s |");
    println!("|---|---|---|---|---|---|---|");

    let small =
        b"GET /bucket/key HTTP/1.1\r\nhost: localhost:9000\r\nuser-agent: curl/8.5.0\r\naccept: */*\r\n\r\n";
    let s3 = b"PUT /photos/2026/12/21/IMG_0042.jpeg?partNumber=3&uploadId=VXBsb2FkIElE HTTP/1.1\r\nhost: storage.example.com\r\nuser-agent: aws-sdk-rust/1.3.10 os/linux lang/rust/1.88.0\r\ncontent-type: application/octet-stream\r\ncontent-length: 8388608\r\nx-amz-content-sha256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\r\nx-amz-date: 20261221T225311Z\r\nauthorization: AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20261221/us-east-1/s3/aws4_request, SignedHeaders=content-length;content-type;host;x-amz-content-sha256;x-amz-date, Signature=fe5f80f77d5fa3beca038a248ff027d0445342fe2855ddc963176630326f1024\r\nconnection: keep-alive\r\n\r\n";
    for (name, req) in [("small request", &small[..]), ("S3 upload request", &s3[..])] {
        // What a parser searches: from each line's start to the buffer's end
        // for its CRLF, and each line for its colon.
        let text = std::str::from_utf8(req).unwrap();
        let mut rest = text;
        let (mut tails, mut lines) = (Vec::new(), Vec::new());
        while let Some(end) = rest.find("\r\n") {
            tails.push(rest.as_bytes().to_vec());
            if rest[..end].contains(": ") && !tails[1..].is_empty() {
                lines.push(rest.as_bytes()[..end].to_vec());
            }
            rest = &rest[end + 2..];
        }
        array(&format!("{name} ({} B): end of head", req.len()), &[req.to_vec()], b"\r\n\r\n");
        array(&format!("{name}: all {} line ends", tails.len()), &tails, b"\r\n");
        byte(&format!("{name}: all {} colons", lines.len()), &lines, b':');
    }

    let lines = log_lines(1000);
    let joined = [lines.concat()];
    substring("1000 log lines one by one: `timeout`", &lines, b"timeout");
    substring("1000 log lines one by one: `status=404`", &lines, b"status=404");
    substring("1000 log lines one by one: `zzqx` (absent)", &lines, b"zzqx");
    substring("log buffer: `zzqx` (absent)", &joined, b"zzqx");
    substring("log buffer: `timeout`", &joined, b"timeout");
    substring("log buffer: ` request to` (common letters)", &joined, b" request to");
    substring("log buffer: 44-byte needle", &joined, b"method=PATCH path=/api/v1/orders/recent stat");

    for n in ["request", "DELETE", "ms=3", "path=/api", "status=404", "200"] {
        every(&format!("log buffer: every `{n}`"), &joined, n.as_bytes());
    }

    for n in [1, 4, 8, 16, 24, 32, 48, 64, 128, 256, 1 << 10, 1 << 16] {
        byte(&format!("byte absent from {n} B"), &[vec![b'a'; n]], b'!');
    }
    substring(
        "64 KiB of `a`: 1000 x `a` then `b`",
        &[vec![b'a'; 1 << 16]],
        &[&[b'a'; 1000][..], b"b"].concat(),
    );
}
