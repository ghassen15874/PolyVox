//! Audio upload validation, managed voice path containment, and consent checks.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

pub const MAX_UPLOAD_AUDIO_BYTES: usize = 32 * 1024 * 1024; // 32 MiB
pub const MIN_UPLOAD_AUDIO_BYTES: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioContainer {
    Wav,
    Flac,
    Ogg,
}

impl AudioContainer {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Wav => "wav",
            Self::Flac => "flac",
            Self::Ogg => "ogg",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Flac => "audio/flac",
            Self::Ogg => "audio/ogg",
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

pub fn is_safe_entity_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 96
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

pub fn validate_uploaded_audio(
    bytes: &[u8],
    content_type: Option<&str>,
) -> Result<AudioContainer, String> {
    if bytes.len() < MIN_UPLOAD_AUDIO_BYTES {
        return Err(format!(
            "Audio file is too small ({} bytes; minimum {} bytes)",
            bytes.len(),
            MIN_UPLOAD_AUDIO_BYTES
        ));
    }
    if bytes.len() > MAX_UPLOAD_AUDIO_BYTES {
        return Err(format!(
            "Audio file exceeds maximum size of {} bytes",
            MAX_UPLOAD_AUDIO_BYTES
        ));
    }

    let container = if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        AudioContainer::Wav
    } else if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        AudioContainer::Flac
    } else if bytes.len() >= 4 && &bytes[0..4] == b"OggS" {
        AudioContainer::Ogg
    } else {
        return Err(
            "Unsupported or corrupt audio container header; expected WAV (RIFF/WAVE), FLAC (fLaC), or OGG (OggS)".into(),
        );
    };

    if let Some(ct) = content_type {
        let lower = ct.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        if !lower.is_empty()
            && !matches!(
                lower.as_str(),
                "audio/wav"
                    | "audio/x-wav"
                    | "audio/wave"
                    | "audio/vnd.wave"
                    | "audio/flac"
                    | "audio/x-flac"
                    | "audio/ogg"
                    | "application/ogg"
                    | "application/octet-stream"
            )
        {
            return Err(format!(
                "Disallowed uploaded Content-Type '{lower}'; expected audio/wav, audio/flac, or audio/ogg"
            ));
        }
    }

    Ok(container)
}

pub fn voice_managed_dir(data_dir: &Path, voice_id: &str) -> Result<PathBuf, String> {
    if !is_safe_entity_id(voice_id) {
        return Err("Invalid voice identifier format".into());
    }
    Ok(data_dir.join("voices").join(voice_id))
}

pub fn validate_path_inside_data_dir(data_dir: &Path, raw_path: &str) -> Result<PathBuf, String> {
    let base = std::fs::canonicalize(data_dir)
        .map_err(|e| format!("Server data_dir unavailable: {e}"))?;
    let candidate = std::fs::canonicalize(Path::new(raw_path)).map_err(|_| {
        "Referenced file path does not exist or is outside application-managed storage".to_string()
    })?;
    if !candidate.starts_with(&base) {
        return Err(
            "Security error: reference paths must stay within application-managed storage; use voice cloning upload instead".into(),
        );
    }
    Ok(candidate)
}

pub fn parse_bool_field(val: &str) -> Option<bool> {
    match val.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

pub fn validate_owner_type(raw: &str) -> Result<&'static str, String> {
    match raw.trim() {
        "self" => Ok("self"),
        "explicit_written_permission" => Ok("explicit_written_permission"),
        "public_domain" => Ok("public_domain"),
        _ => Err(
            "owner_type must be one of: 'self', 'explicit_written_permission', 'public_domain'"
                .into(),
        ),
    }
}

pub fn validate_speaker_tag(tag: &str) -> Result<String, String> {
    let t = tag.trim();
    let Some(rest) = t.strip_prefix("<|speaker:") else {
        return Err("speaker_tag must use Drama 3 format '<|speaker:0|>'..'<|speaker:15|>'".into());
    };
    let Some(num_str) = rest.strip_suffix("|>") else {
        return Err("speaker_tag must end with '|>'".into());
    };
    let n: u8 = num_str
        .parse()
        .map_err(|_| "speaker_tag index must be an integer between 0 and 15".to_string())?;
    if n > 15 {
        return Err("speaker_tag index must be between 0 and 15".into());
    }
    Ok(format!("<|speaker:{n}|>"))
}

pub fn validate_hex_color(color: &str) -> Result<String, String> {
    let c = color.trim();
    if c.len() == 7 && c.starts_with('#') && c[1..].bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok(c.to_string());
    }
    Err("avatar_color must be a 6-digit hex string such as '#4F46E5'".into())
}

pub fn compose_character_prompt(
    default_instructions: &str,
    speaker_tag: Option<&str>,
    raw_input: &str,
) -> String {
    let trimmed_in = raw_input.trim();
    let instr = default_instructions.trim();

    // Separate leading <|speaker:N|> tag if caller passed one, so speaker token remains first.
    let (explicit_speaker, body) = if let Some(rest) = trimmed_in.strip_prefix("<|speaker:") {
        if let Some(end_idx) = rest.find("|>") {
            let tag_end = "<|speaker:".len() + end_idx + 2;
            (
                Some(trimmed_in[..tag_end].to_string()),
                trimmed_in[tag_end..].trim_start(),
            )
        } else {
            (None, trimmed_in)
        }
    } else {
        (None, trimmed_in)
    };

    let mut parts: Vec<String> = Vec::new();
    if let Some(sp) = explicit_speaker {
        parts.push(sp);
    } else if let Some(st) = speaker_tag {
        if !st.trim().is_empty() {
            parts.push(st.trim().to_string());
        }
    }

    if !instr.is_empty() && !body.starts_with(instr) {
        parts.push(instr.to_string());
    }
    if !body.is_empty() {
        parts.push(body.to_string());
    }
    parts.join(" ")
}

pub const MAX_UPLOAD_IMAGE_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
pub const MIN_UPLOAD_IMAGE_BYTES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageContainer {
    Png,
    Jpeg,
    Webp,
}

impl ImageContainer {
    pub fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Webp => "webp",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
        }
    }
}

pub fn validate_uploaded_image(
    bytes: &[u8],
    content_type: Option<&str>,
) -> Result<ImageContainer, String> {
    if bytes.len() < MIN_UPLOAD_IMAGE_BYTES {
        return Err(format!(
            "Image file is too small ({} bytes; minimum {} bytes)",
            bytes.len(),
            MIN_UPLOAD_IMAGE_BYTES
        ));
    }
    if bytes.len() > MAX_UPLOAD_IMAGE_BYTES {
        return Err(format!(
            "Image file exceeds maximum size of {} bytes",
            MAX_UPLOAD_IMAGE_BYTES
        ));
    }

    let container = if bytes.len() >= 8 && bytes[0..8] == *b"\x89PNG\r\n\x1a\n" {
        ImageContainer::Png
    } else if bytes.len() >= 3 && bytes[0..3] == [0xFF, 0xD8, 0xFF] {
        ImageContainer::Jpeg
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        ImageContainer::Webp
    } else {
        return Err("Unsupported or corrupt image header; expected PNG, JPEG, or WebP".into());
    };

    if let Some(ct) = content_type {
        let lower = ct.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        if !lower.is_empty()
            && !matches!(
                lower.as_str(),
                "image/png" | "image/jpeg" | "image/jpg" | "image/webp" | "application/octet-stream"
            )
        {
            return Err(format!(
                "Disallowed uploaded Content-Type '{lower}'; expected image/png, image/jpeg, or image/webp"
            ));
        }
    }

    Ok(container)
}

pub fn character_managed_dir(data_dir: &Path, character_id: &str) -> Result<PathBuf, String> {
    if !is_safe_entity_id(character_id) {
        return Err("Invalid character identifier format".into());
    }
    Ok(data_dir.join("characters").join(character_id))
}
