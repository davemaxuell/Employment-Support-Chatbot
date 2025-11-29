import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.cv_agent import parse_pdf_with_docling

def create_dummy_pdf(filename="test_cv.pdf"):
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(filename)
    c.drawString(100, 750, "Test CV")
    c.drawString(100, 730, "Name: John Doe")
    c.drawString(100, 710, "Skills: Python, React, AI")
    c.save()
    print(f"Created dummy PDF: {filename}")

def test_parsing():
    pdf_path = "test_cv.pdf"
    if not os.path.exists(pdf_path):
        try:
            import reportlab
            create_dummy_pdf(pdf_path)
        except ImportError:
            print("Reportlab not installed, skipping PDF creation. Please provide a 'test_cv.pdf'.")
            return

    print(f"Testing docling parsing on {pdf_path}...")
    try:
        markdown = parse_pdf_with_docling(pdf_path)
        print("\n--- Parsed Markdown ---")
        print(markdown)
        print("-----------------------")
        if "John Doe" in markdown or "Test CV" in markdown:
            print("✅ Parsing Successful!")
        else:
            print("⚠️ Parsing finished but content might be missing.")
    except Exception as e:
        print(f"❌ Parsing Failed: {e}")
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

if __name__ == "__main__":
    test_parsing()
