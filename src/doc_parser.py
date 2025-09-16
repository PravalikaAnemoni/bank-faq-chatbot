import pdfplumber
import docx
import email
from typing import List

def parse_pdf(content: bytes) -> List[str]:
    chunks = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                chunks.extend([para.strip() for para in text.split('\n') if para.strip()])
    return chunks

def parse_docx(content: bytes) -> List[str]:
    chunks = []
    doc = docx.Document(io.BytesIO(content))
    for para in doc.paragraphs:
        if para.text.strip():
            chunks.append(para.text.strip())
    return chunks

def parse_email(content: bytes) -> List[str]:
    msg = email.message_from_bytes(content)
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                body += part.get_payload(decode=True).decode(errors="ignore")
    else:
        body = msg.get_payload(decode=True).decode(errors="ignore")
    return [line.strip() for line in body.split('\n') if line.strip()]

def parse_document(content: bytes, ext: str) -> List[str]:
    import io
    if ext == ".pdf":
        return parse_pdf(content)
    elif ext == ".docx":
        return parse_docx(content)
    elif ext in [".eml", ".msg"]:
        return parse_email(content)
    else:
        raise ValueError("Unsupported file type")