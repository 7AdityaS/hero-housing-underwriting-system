import os
from pypdf import PdfWriter


def create_sample_pdfs():
    os.makedirs("data/sample_docs", exist_ok=True)

    # 1. Genuine PDF (Clean Core Banking Metadata, CreationDate == ModDate)
    w_clean = PdfWriter()
    w_clean.add_blank_page(width=612, height=792)
    w_clean.add_metadata({
        "/Creator": "Finacle Core Banking e-Sign Engine v4.2",
        "/Producer": "DigiLocker Verified PDF Service",
        "/CreationDate": "D:20261101100000Z",
        "/ModDate": "D:20261101100000Z",
        "/Title": "Verified Property Sale Deed - ABCPS1234K",
    })
    with open("data/sample_docs/genuine_sale_deed.pdf", "wb") as f:
        w_clean.write(f)

    # 2. Tampered PDF (Canva/ilovepdf Metadata Signature + Mismatched ModDate)
    w_tampered = PdfWriter()
    w_tampered.add_blank_page(width=612, height=792)
    w_tampered.add_metadata({
        "/Creator": "Canva PDF Editor",
        "/Producer": "ilovepdf Modification Engine",
        "/CreationDate": "D:20261015090000Z",
        "/ModDate": "D:20261105221500Z",
        "/Title": "Edited Salary Slip",
    })
    with open("data/sample_docs/tampered_payslip.pdf", "wb") as f:
        w_tampered.write(f)

    print("✅ Created data/sample_docs/genuine_sale_deed.pdf and tampered_payslip.pdf!")


if __name__ == "__main__":
    create_sample_pdfs()