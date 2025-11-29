import sys
import os
import traceback
from reportlab.pdfgen import canvas

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from app.cv_agent import parse_pdf_with_docling
except ImportError as e:
    print(f"❌ Failed to import cv_agent: {e}")
    sys.exit(1)

def create_dummy_pdf(filename="debug_cv.pdf"):
    try:
        c = canvas.Canvas(filename)
        c.drawString(100, 750, "Debug CV")
        c.drawString(100, 730, "Name: Debug User")
        c.drawString(100, 710, "Skills: Python, Debugging")
        c.save()
        print(f"✅ Created dummy PDF: {filename}")
        return True
    except Exception as e:
        print(f"❌ Failed to create dummy PDF: {e}")
        return False

def test_parsing():
    pdf_path = "debug_cv.pdf"
    if not os.path.exists(pdf_path):
        if not create_dummy_pdf(pdf_path):
            return

    print(f"🔍 Testing docling parsing on {pdf_path}...")
    try:
        markdown = parse_pdf_with_docling(pdf_path)
        if markdown:
            print("\n--- Parsed Markdown ---")
            print(markdown)
            print("-----------------------")
            print("✅ Parsing Successful!")
        else:
            print("⚠️ Parsing returned empty string.")
    except Exception as e:
        print(f"❌ Parsing Failed with Exception:")
        traceback.print_exc()
    finally:
        if os.path.exists(pdf_path):
            try:
                os.remove(pdf_path)
                print("🧹 Cleaned up dummy PDF.")
            except:
                pass

if __name__ == "__main__":
    test_parsing()
