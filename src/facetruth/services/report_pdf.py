"""Professional PDF forensic report generator using ReportLab."""

from datetime import datetime
import io
from pathlib import Path
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from facetruth.core.models import ImageAnalysisResult


def export_forensic_pdf(result: ImageAnalysisResult, output_path: str) -> Path:
    """Generate a structured multi-section forensic PDF report for an analysis result."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FTTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "FTSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=12,
    )
    section_style = ParagraphStyle(
        "FTSection",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#0F172A"),
        spaceBefore=10,
        spaceAfter=6,
    )

    story = []
    story.append(Paragraph("FaceTruth AI — Forensic Authenticity Report", title_style))
    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; "
            f"Source: {Path(result.source_path).name} &nbsp;|&nbsp; "
            f"Inference Time: {result.inference_ms:.1f} ms",
            subtitle_style,
        )
    )

    # Summary Table
    verdict_color = (
        "#DC2626"
        if result.overall_verdict_level == "ai"
        else ("#16A34A" if result.overall_verdict_level == "human" else "#D97706")
    )
    summary_data = [
        ["Overall Verdict", "AI Probability", "Human Probability", "Detected Faces", "Resolution"],
        [
            Paragraph(f"<b><font color='{verdict_color}'>{result.overall_verdict}</font></b>", styles["Normal"]),
            f"{result.overall_ai_percent:.1f}%",
            f"{result.overall_human_percent:.1f}%",
            str(sum(0 if f.is_full_frame_fallback else 1 for f in result.faces)),
            f"{result.image_width} x {result.image_height} px",
        ],
    ]
    summary_table = Table(summary_data, colWidths=[45 * mm, 32 * mm, 35 * mm, 30 * mm, 34 * mm])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC")]),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 8))

    # Per-face forensic breakdown
    story.append(Paragraph("Per-Face Forensic Breakdown", section_style))
    for face in result.faces:
        label = "Full Frame (No Face Box)" if face.is_full_frame_fallback else f"Face #{face.face_index + 1}"
        story.append(
            Paragraph(
                f"<b>{label}</b> — Verdict: <b>{face.verdict}</b> "
                f"(AI: {face.ai_percent:.1f}% | Human: {face.human_percent:.1f}% | "
                f"Quality: {face.quality.overall_score:.1f}/100)",
                styles["Normal"],
            )
        )
        story.append(Spacer(1, 4))

        if face.crop_rgb is not None:
            buf_crop = io.BytesIO()
            Image.fromarray(face.crop_rgb).save(buf_crop, format="PNG")
            buf_crop.seek(0)
            img_crop = RLImage(buf_crop, width=36 * mm, height=36 * mm)

            if face.heatmap_rgb is not None:
                buf_heat = io.BytesIO()
                Image.fromarray(face.heatmap_rgb).save(buf_heat, format="PNG")
                buf_heat.seek(0)
                img_heat = RLImage(buf_heat, width=36 * mm, height=36 * mm)
                img_row = [[img_crop, img_heat]]
                cap_row = [["Aligned Face Crop", "Artifact XAI Heatmap"]]
                img_tbl = Table(img_row + cap_row, colWidths=[42 * mm, 42 * mm])
                img_tbl.setStyle(
                    TableStyle(
                        [
                            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                            ("FONTSIZE", (0, 1), (-1, 1), 8),
                            ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#475569")),
                        ]
                    )
                )
                story.append(img_tbl)
                story.append(Spacer(1, 4))

        gen_rows = [["Generator / Class", "Likelihood"]]
        for g_name, g_val in face.generator_scores.items():
            gen_rows.append([g_name, f"{g_val:.1f}%"])
        gen_tbl = Table(gen_rows, colWidths=[85 * mm, 35 * mm])
        gen_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ALIGN", (1, 0), (1, -1), "RIGHT"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(gen_tbl)
        story.append(Spacer(1, 8))

    # Metadata & Provenance
    story.append(Paragraph("Metadata & Container Provenance", section_style))
    meta_rows = [
        ["Format", result.metadata.file_format],
        ["Camera EXIF", result.metadata.camera_info],
        ["AI Tool Signature", result.metadata.ai_software_detected or "None detected"],
        ["Integrity Score", f"{result.metadata.integrity_score:.0f} / 100"],
        ["Findings", "; ".join(result.metadata.flags) or "None"],
    ]
    meta_tbl = Table(meta_rows, colWidths=[42 * mm, 134 * mm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_tbl)

    doc.build(story)
    return out
