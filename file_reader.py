import io
import csv
import email
from email import policy

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None


def extract_text_from_file(filename: str, raw_bytes: bytes):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    meta = {
        "filename": filename,
        "file_type": ext.upper(),
        "size_kb": round(len(raw_bytes) / 1024, 2),
    }

    if ext == "pdf":
        if PdfReader is None:
            raise ImportError("pypdf library install nahi hai.")
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages_text = [page.extract_text() or "" for page in reader.pages]
        meta["pages"] = len(reader.pages)
        return "\n".join([p for p in pages_text if p.strip()]).strip(), meta

    elif ext == "docx":
        if Document is None:
            raise ImportError("python-docx library install nahi hai.")
        doc = Document(io.BytesIO(raw_bytes))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs).strip(), meta

    elif ext == "eml":
        msg = email.message_from_bytes(raw_bytes, policy=policy.default)
        subject = msg.get("subject", "")
        sender = msg.get("from", "")
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body += (part.get_content() or "") + "\n"
        else:
            body = msg.get_content() or ""
        meta["sender"] = sender
        meta["subject"] = subject
        combined = f"Subject: {subject}\nFrom: {sender}\n\n{body}".strip()
        return combined, meta

    elif ext in ("txt", "log", "md"):
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = raw_bytes.decode("latin-1", errors="ignore")
        return text.strip(), meta

    else:
        raise ValueError(f"Unsupported format: .{ext}. Please upload PDF, DOCX, TXT, or EML.")


def parse_csv_bytes(raw_bytes: bytes):
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1", errors="ignore")

    reader = csv.DictReader(io.StringIO(text))
    headers = reader.fieldnames or []
    rows = list(reader)
    return headers, rows
