//! Local-first security helpers: model name validation and loopback Host/Origin guards.

const RESERVED_WIN_NAMES: &[&str] = &[
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

const LOOPBACK_HOSTS: &[&str] = &["127.0.0.1", "localhost", "::1", "[::1]", "testserver"];

pub fn validate_model_name(name: &str) -> Result<String, String> {
    if name.is_empty() || name.len() > 64 {
        return Err("Invalid model name: length must be 1..=64.".into());
    }
    let bytes = name.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return Err("Invalid model name: must start with an ASCII letter or digit.".into());
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err("Invalid model name: only letters, digits, '_', '-', '.' are allowed.".into());
    }
    if name.ends_with('.') || name.contains("..") {
        return Err(format!("Invalid model name: {name:?}"));
    }
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    if RESERVED_WIN_NAMES.contains(&stem.as_str()) {
        return Err(format!("Invalid model name (reserved): {name:?}"));
    }
    Ok(name.to_string())
}

fn extract_hostname(host_header: &str) -> String {
    let h = host_header.trim().to_ascii_lowercase();
    if h.starts_with('[') {
        if let Some(end) = h.find(']') {
            return h[..=end].to_string();
        }
    }
    if h.matches(':').count() == 1 {
        h.rsplit_once(':').map(|(a, _)| a.to_string()).unwrap_or(h)
    } else {
        h
    }
}

pub fn is_allowed_host(host_header: Option<&str>, extra_hosts: &[String]) -> bool {
    let Some(raw) = host_header else {
        return false;
    };
    if raw.is_empty() {
        return false;
    }
    let host = extract_hostname(raw);
    LOOPBACK_HOSTS.contains(&host.as_str()) || extra_hosts.iter().any(|e| e == &host)
}

pub fn is_allowed_origin(origin: Option<&str>, extra_hosts: &[String]) -> bool {
    let Some(raw) = origin else {
        return true; // Non-browser clients omit Origin
    };
    if raw.is_empty() || raw == "null" {
        return false;
    }
    let Some((scheme, rest)) = raw.split_once("://") else {
        return false;
    };
    if !matches!(scheme, "http" | "https" | "tauri") {
        return false;
    }
    let authority = rest.split('/').next().unwrap_or("");
    let host = extract_hostname(authority);
    LOOPBACK_HOSTS.contains(&host.as_str())
        || host == "tauri.localhost"
        || extra_hosts.iter().any(|e| e == &host)
}
