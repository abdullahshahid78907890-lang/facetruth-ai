"""EXIF, PNG metadata chunk, and AI provenance (C2PA / generator signature) inspector."""

from pathlib import Path
from typing import Dict, List, Optional
from PIL import Image, ExifTags

from facetruth.core.models import MetadataReport

AI_SIGNATURES = {
    "midjourney": "Midjourney",
    "stable diffusion": "Stable Diffusion",
    "sdxl": "Stable Diffusion XL",
    "automatic1111": "Stable Diffusion (A1111)",
    "comfyui": "ComfyUI / Diffusion",
    "dall-e": "DALL-E",
    "dall·e": "DALL-E",
    "openai": "OpenAI / DALL-E",
    "sora": "OpenAI Sora",
    "adobe firefly": "Adobe Firefly",
    "firefly": "Adobe Firefly",
    "black forest labs": "Flux",
    "flux": "Flux",
    "imagen": "Google Imagen",
    "gemini": "Google Gemini AI",
    "grok": "xAI Grok",
    "recraft": "Recraft AI",
    "krea": "Krea AI",
    "freepik": "Freepik AI",
    "c2pa": "C2PA Content Credentials",
    "bing image creator": "DALL-E / Bing",
    "leonardo.ai": "Leonardo AI",
    "ideogram": "Ideogram",
    "novelai": "NovelAI",
    "civitai": "Civitai / Diffusion",
    "seaart": "SeaArt AI",
    "facefusion": "FaceFusion Deepfake",
    "deepfacelab": "DeepFaceLab",
}


def inspect_metadata(image_path: Optional[str]) -> MetadataReport:
    """Inspect image EXIF tags and PNG text chunks for camera provenance or AI tool markers."""
    if not image_path:
        return MetadataReport(
            file_format="STREAM",
            has_camera_exif=False,
            camera_info="Live Camera / In-Memory Frame",
            ai_software_detected=None,
            flags=["Live frame — no file container metadata"],
            integrity_score=50.0,
        )

    path = Path(image_path)
    if not path.exists():
        return MetadataReport(
            file_format="UNKNOWN",
            has_camera_exif=False,
            camera_info="Unavailable",
            ai_software_detected=None,
            flags=["File not found on disk"],
            integrity_score=50.0,
        )

    raw_tags: Dict[str, str] = {}
    flags: List[str] = []
    ai_detected: Optional[str] = None
    camera_make = ""
    camera_model = ""
    has_camera_exif = False
    file_format = path.suffix.lstrip(".").upper() or "IMG"

    try:
        with Image.open(path) as img:
            file_format = img.format or file_format
            ext = path.suffix.lstrip(".").upper()
            if ext == "PNG" and file_format == "JPEG":
                flags.append("Format mismatch: JPEG stream stored with .png extension")
            elif ext in {"JPG", "JPEG"} and file_format == "PNG":
                flags.append("Format mismatch: PNG stream stored with .jpg extension")

            # 1. Inspect PNG/WebP info chunks (where SD/ComfyUI/Midjourney often embed prompts)
            for k, v in img.info.items():
                val_str = str(v)
                raw_tags[str(k)] = val_str[:300]
                lower_blob = f"{k} {val_str}".lower()
                for sig, label in AI_SIGNATURES.items():
                    if sig in lower_blob:
                        ai_detected = label
                        flags.append(f"AI metadata marker found in '{k}': {label}")
                        break
                if k.lower() in {"parameters", "prompt", "workflow"} and not ai_detected:
                    ai_detected = "Stable Diffusion / ComfyUI"
                    flags.append(f"Generation prompt/workflow chunk detected ('{k}')")

            # 2. Inspect EXIF tags
            exif = img.getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                    val_str = str(value)
                    raw_tags[tag_name] = val_str[:250]
                    if tag_name == "Make":
                        camera_make = val_str.strip()
                    elif tag_name == "Model":
                        camera_model = val_str.strip()

                    lower_val = val_str.lower()
                    for sig, label in AI_SIGNATURES.items():
                        if sig in lower_val and not ai_detected:
                            ai_detected = label
                            flags.append(f"AI software tag in EXIF '{tag_name}': {label}")

                if camera_make or camera_model:
                    has_camera_exif = True
                    flags.append(f"Camera EXIF present: {camera_make} {camera_model}".strip())
    except Exception as exc:
        flags.append(f"Metadata parse note: {exc}")

    # 3. Raw byte scan for XMP/C2PA markers when not already spotted
    if not ai_detected:
        try:
            head_bytes = path.read_bytes()[:262144].lower()
            for sig, label in AI_SIGNATURES.items():
                if sig.encode("utf-8") in head_bytes:
                    ai_detected = label
                    flags.append(f"Embedded XMP/C2PA signature detected: {label}")
                    break
        except Exception:
            pass

    if ai_detected:
        integrity_score = 12.0
    elif has_camera_exif:
        integrity_score = 88.0
    else:
        integrity_score = 48.0
        if not flags:
            flags.append("No camera EXIF or AI container tags (stripped or re-saved)")

    camera_info = f"{camera_make} {camera_model}".strip() if has_camera_exif else "No Camera EXIF"

    return MetadataReport(
        file_format=file_format,
        has_camera_exif=has_camera_exif,
        camera_info=camera_info,
        ai_software_detected=ai_detected,
        flags=flags,
        integrity_score=integrity_score,
        raw_tags=raw_tags,
    )
