import requests, sys, os, mimetypes
url = "http://127.0.0.1:8000/api/rag/ingest_files"
paths = sys.argv[1:]
files = []
for p in paths:
    name = os.path.basename(p)
    mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document" if name.lower().endswith(".docx") else "text/plain"
    files.append(("files", (name, open(p, "rb"), mime)))
r = requests.post(url, files=files, timeout=120)
print(r.status_code, r.text)
