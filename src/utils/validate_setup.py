"""
Pre-flight validation script.
Run this before executing the main pipeline to check setup.
"""

import sys
import os
from pathlib import Path


def check_python_version():
    """Check Python version."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print("Python 3.9+ required")
        print(f"  Current: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    return True


def check_dependencies():
    """Check if required packages are installed."""
    required = [
        "pdfplumber",
        "fitz",  # PyMuPDF
        "nltk",
        "numpy",
        ("google.genai", "google-genai"),
        "networkx",
    ]
    
    optional = ["langfuse"]
    
    missing = []
    for package in required:
        if isinstance(package, tuple):
            module_name, display_name = package
        else:
            module_name = display_name = package
            
        try:
            __import__(module_name)
            print(f"{display_name} installed")
        except ImportError:
            print(f"{display_name} NOT installed")
            missing.append(display_name)
    
    for package in optional:
        try:
            __import__(package)
            print(f"{package} installed (optional)")
        except ImportError:
            print(f"! {package} NOT installed (optional, for cost tracking)")
    
    return len(missing) == 0


def check_environment_variables():
    """Check environment variables."""
    google_key = os.getenv("GOOGLE_API_KEY")
    
    if not google_key:
        print("GOOGLE_API_KEY not set")
        print("  Set in .env file or environment")
        return False
    
    print("GOOGLE_API_KEY set")
    
    # Check optional Langfuse vars
    langfuse_pub = os.getenv("LANGFUSE_PUBLIC_KEY")
    langfuse_sec = os.getenv("LANGFUSE_SECRET_KEY")
    
    if langfuse_pub and langfuse_sec:
        print("Langfuse credentials set")
    else:
        print("! Langfuse credentials not set (optional)")
    
    return True


def check_directory_structure():
    """Check directory structure."""
    required_dirs = [
        "../data/raw",
        "pipeline",
        "../prompts",
        "../logs",
        "../evaluation",
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"{dir_path}/ exists")
        else:
            print(f"{dir_path}/ NOT found")
            all_exist = False
    
    return all_exist


def check_input_pdf():
    """Check if input PDF exists."""
    pdf_path = Path("../data/raw/Volume1.pdf")
    
    if pdf_path.exists():
        size_mb = pdf_path.stat().st_size / (1024 * 1024)
        print(f"Input PDF found ({size_mb:.2f} MB)")
        return True
    else:
        print("Input PDF NOT found at ../data/raw/Volume1.pdf")
        print("  Place your PDF file there before running pipeline")
        return False


def check_prompts():
    """Check if prompt files exist."""
    prompts = [
        "../prompts/page_classifier.txt",
        "../prompts/chunk_annotation.txt",
        "../prompts/answer_generator_pro_bjp.txt",
    ]
    
    all_exist = True
    for prompt_path in prompts:
        path = Path(prompt_path)
        if path.exists():
            print(f"{prompt_path} exists")
        else:
            print(f"{prompt_path} NOT found")
            all_exist = False
    
    return all_exist


def check_nltk_data():
    """Check if NLTK data is downloaded."""
    try:
        import nltk
        nltk.data.find('tokenizers/punkt')
        print("NLTK punkt tokenizer available")
        return True
    except LookupError:
        print("NLTK punkt tokenizer NOT downloaded")
        print("  Run: python -c \"import nltk; nltk.download('punkt')\"")
        return False
    except ImportError:
        print("NLTK not installed")
        return False


def main():
    """Run all validation checks."""
    print("=" * 80)
    print("PRE-FLIGHT VALIDATION")
    print("=" * 80)
    print()
    
    checks = [
        ("Python Version", check_python_version),
        ("Dependencies", check_dependencies),
        ("Environment Variables", check_environment_variables),
        ("Directory Structure", check_directory_structure),
        ("Input PDF", check_input_pdf),
        ("Prompt Files", check_prompts),
        ("NLTK Data", check_nltk_data),
    ]
    
    results = []
    
    for name, check_func in checks:
        print(f"\n--- {name} ---")
        try:
            result = check_func()
            results.append((name, result))
        except Exception as e:
            print(f"Check failed with error: {e}")
            results.append((name, False))
    
    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY")
    print("=" * 80)
    
    all_passed = all(result for _, result in results)
    
    for name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{status:10} {name}")
    
    print("=" * 80)
    
    if all_passed:
        print("\nALL CHECKS PASSED - Ready to run pipeline!")
        print("\nRun: python main.py --mode pipeline")
        return 0
    else:
        print("\nSOME CHECKS FAILED - Fix issues before running pipeline")
        print("\nSee messages above for details")
        return 1


if __name__ == "__main__":
    sys.exit(main())
