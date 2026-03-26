"""
Master Pipeline Runner for Dual SemRAG.

Runs the complete pipeline:
1. Entity Extraction (standard + annotated)
2. Graph Building (standard + annotated)
3. Pinecone Upload (both indexes)
4. Comparison (optional)
"""

import sys
import subprocess
from pathlib import Path

from src.config import (
    ENTITIES_FILE,
    ENTITIES_ANNO_FILE,
    GRAPH_FILE,
    GRAPH_ANNO_FILE,
    PROJECT_ROOT,
)


def print_banner(text: str):
    """Print a styled banner."""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")


def run_script(script_name: str, description: str) -> bool:
    """Run a Python script.
    
    Args:
        script_name: Name of script (e.g., "entity_extraction_pipeline.py")
        description: Human-readable description
    
    Returns:
        True if successful, False otherwise
    """
    print_banner(description)
    
    script_path = PROJECT_ROOT / script_name
    if not script_path.exists():
        print(f"❌ Script not found: {script_path}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            check=True,
            text=True,
        )
        print(f"\n✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"\n❌ {description} failed: {e}")
        return False


def check_files_exist(files: list, description: str) -> bool:
    """Check if files exist."""
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        print(f"❌ Missing files for {description}:")
        for f in missing:
            print(f"  - {f}")
        return False
    print(f"✓ All files present for {description}")
    return True


def main():
    """Run the complete dual SemRAG pipeline."""
    print_banner("DUAL SEMRAG MASTER PIPELINE")
    print("This will run:")
    print("  1. Entity Extraction (standard + annotated)")
    print("  2. Graph Building (standard + annotated)")
    print("  3. Pinecone Upload (both indexes)")
    print("  4. Comparison (optional)")
    print("\nPress Ctrl+C to cancel at any time.")
    print("-"*70)
    
    # Step 1: Entity Extraction
    if not run_script(
        "entity_extraction_pipeline.py",
        "STEP 1: Entity Extraction"
    ):
        print("\n❌ Pipeline aborted at entity extraction")
        return
    
    # Verify entity files
    entity_files = [ENTITIES_FILE, ENTITIES_ANNO_FILE]
    if not check_files_exist(entity_files, "entity extraction"):
        print("\n❌ Pipeline aborted - entity files missing")
        return
    
    # Step 2: Graph Building
    if not run_script(
        "graph_building_pipeline.py",
        "STEP 2: Graph Building"
    ):
        print("\n❌ Pipeline aborted at graph building")
        return
    
    # Verify graph files
    graph_files = [GRAPH_FILE, GRAPH_ANNO_FILE]
    if not check_files_exist(graph_files, "graph building"):
        print("\n❌ Pipeline aborted - graph files missing")
        return
    
    # Step 3: Pinecone Upload
    if not run_script(
        "upload_pinecone.py",
        "STEP 3: Pinecone Upload"
    ):
        print("\n❌ Pipeline aborted at Pinecone upload")
        print("Note: You can retry Pinecone upload separately with: python upload_pinecone.py")
        return
    
    # Step 4: Comparison (optional)
    print_banner("STEP 4: Comparison (Optional)")
    print("Would you like to run the comparison now? (y/n)")
    response = input("> ").strip().lower()
    
    if response in ["y", "yes"]:
        run_script(
            "compare_semrags.py",
            "STEP 4: SemRAG Comparison"
        )
    else:
        print("Skipping comparison. Run later with: python compare_semrags.py")
    
    # Final summary
    print_banner("PIPELINE COMPLETE")
    print("✓ Entity extraction completed")
    print("✓ Graph building completed")
    print("✓ Pinecone upload completed")
    
    print("\nNext steps:")
    print("  - Review graphs: GRAPH_FILE, GRAPH_ANNO_FILE")
    print("  - Test retrieval: python compare_semrags.py")
    print("  - Query Pinecone indexes directly for custom tests")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n❌ Pipeline cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Pipeline failed: {e}")
        sys.exit(1)
