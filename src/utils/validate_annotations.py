"""
Automated Annotation Quality Validation Script.

Tests:
1. Schema validation (all layers present, required fields)
2. Coverage metrics (what % of chunks have annotations)
3. Consistency checks (same topics, same annotations?)
4. Missing/null value detection
5. Layer-specific stats
"""

import json
import sys
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, Any, List, Set

from src.config import ANNOTATIONS_FILE


# ===== Schema Definition =====
REQUIRED_LAYERS = ["layer_a_ontological", "layer_b_argumentative", "layer_c_ideological", 
                   "layer_d_political", "layer_e_rhetorical", "layer_f_temporal"]

LAYER_SCHEMA = {
    "layer_a_ontological": ["primary_subject", "secondary_subjects"],
    "layer_b_argumentative": ["argument_type", "logical_modes"],
    "layer_c_ideological": ["primary_compatibility", "secondary_compatibilities", "polarity_axes"],
    "layer_d_political": ["usable_as", "power_position", "target_audiences"],
    "layer_e_rhetorical": ["rhetorical_style", "emotional_charge", "quote_intensity"],
    "layer_f_temporal": ["historical_context", "immediate_trigger", "contemporary_relevance"],
}


class AnnotationValidator:
    def __init__(self, annotations_file: Path):
        self.annotations_file = annotations_file
        self.chunks = []
        self.stats = {
            "total_chunks": 0,
            "annotated_chunks": 0,
            "unannotated_chunks": 0,
            "schema_errors": [],
            "missing_fields": defaultdict(int),
            "layer_stats": defaultdict(lambda: {"present": 0, "missing": 0}),
            "topic_consistency": defaultdict(list),
        }
    
    def load_annotations(self) -> bool:
        """Load annotations from JSONL."""
        if not self.annotations_file.exists():
            print(f"❌ Annotations file not found: {self.annotations_file}")
            return False
        
        try:
            with open(self.annotations_file, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    try:
                        chunk = json.loads(line)
                        self.chunks.append(chunk)
                    except json.JSONDecodeError as e:
                        self.stats["schema_errors"].append(f"Line {i+1}: Invalid JSON - {e}")
            
            self.stats["total_chunks"] = len(self.chunks)
            print(f"✓ Loaded {len(self.chunks)} chunks")
            return True
        except Exception as e:
            print(f"❌ Error loading annotations: {e}")
            return False
    
    def validate_schema(self) -> None:
        """Validate that all chunks have required annotation structure."""
        for i, chunk in enumerate(self.chunks):
            if "annotations" not in chunk or chunk["annotations"] is None:
                self.stats["unannotated_chunks"] += 1
                continue
            
            self.stats["annotated_chunks"] += 1
            annotations = chunk["annotations"]
            
            # Check each required layer
            for layer in REQUIRED_LAYERS:
                if layer not in annotations:
                    self.stats["schema_errors"].append(
                        f"Chunk {chunk.get('chunk_id')}: Missing layer {layer}"
                    )
                    self.stats["layer_stats"][layer]["missing"] += 1
                    continue
                
                self.stats["layer_stats"][layer]["present"] += 1
                
                # Check required fields in this layer
                layer_data = annotations[layer]
                if not isinstance(layer_data, dict):
                    self.stats["schema_errors"].append(
                        f"Chunk {chunk.get('chunk_id')}: {layer} is not a dict"
                    )
                    continue
                
                for field in LAYER_SCHEMA[layer]:
                    if field not in layer_data:
                        self.stats["missing_fields"][f"{layer}.{field}"] += 1
                    elif layer_data[field] is None or (isinstance(layer_data[field], (str, list)) and not layer_data[field]):
                        self.stats["missing_fields"][f"{layer}.{field} (empty)"] += 1
    
    def check_consistency(self) -> None:
        """Check if chunks with same topics have consistent annotations."""
        # Group chunks by primary subject (Layer A)
        by_subject = defaultdict(list)
        for chunk in self.chunks:
            if "annotations" in chunk and chunk["annotations"]:
                ann = chunk["annotations"]
                if "layer_a_ontological" in ann:
                    subject = ann["layer_a_ontological"].get("primary_subject")
                    if subject:
                        by_subject[subject].append(chunk)
        
        # Check consistency within each subject
        consistency_issues = []
        for subject, chunks_list in by_subject.items():
            if len(chunks_list) > 1:
                # Get all layer_d usable_as values for this subject
                usable_as_values = []
                for chunk in chunks_list:
                    if "layer_d_political" in chunk["annotations"]:
                        val = chunk["annotations"]["layer_d_political"].get("usable_as")
                        if val:
                            usable_as_values.append(val)
                
                # If high variance, flag as potential inconsistency
                if usable_as_values:
                    unique_values = set(usable_as_values)
                    if len(unique_values) > 1:
                        consistency_issues.append({
                            "subject": subject,
                            "chunk_count": len(chunks_list),
                            "different_usable_as": list(unique_values),
                        })
        
        self.stats["consistency_issues"] = consistency_issues
    
    def generate_report(self) -> None:
        """Generate and print validation report."""
        print("\n" + "="*70)
        print("ANNOTATION VALIDATION REPORT")
        print("="*70)
        
        # Coverage
        print("\n📊 COVERAGE METRICS")
        print(f"  Total chunks:        {self.stats['total_chunks']}")
        print(f"  Annotated:           {self.stats['annotated_chunks']} ({self.stats['annotated_chunks']/max(1, self.stats['total_chunks'])*100:.1f}%)")
        print(f"  Missing annotations: {self.stats['unannotated_chunks']}")
        
        # Schema validation
        print("\n🔍 SCHEMA VALIDATION")
        if self.stats["schema_errors"]:
            print(f"  ❌ {len(self.stats['schema_errors'])} schema errors found:")
            for error in self.stats["schema_errors"][:10]:
                print(f"     - {error}")
            if len(self.stats["schema_errors"]) > 10:
                print(f"     ... and {len(self.stats['schema_errors']) - 10} more")
        else:
            print(f"  ✓ No schema errors detected")
        
        # Layer statistics
        print("\n📋 LAYER PRESENCE")
        for layer in REQUIRED_LAYERS:
            stats = self.stats["layer_stats"][layer]
            total = stats["present"] + stats["missing"]
            if total > 0:
                pct = stats["present"] / total * 100
                status = "✓" if pct == 100 else "⚠️ " if pct > 90 else "❌"
                print(f"  {status} {layer}: {stats['present']}/{total} ({pct:.1f}%)")
        
        # Missing fields
        print("\n📭 MISSING/EMPTY FIELDS")
        if self.stats["missing_fields"]:
            sorted_missing = sorted(self.stats["missing_fields"].items(), key=lambda x: x[1], reverse=True)
            for field, count in sorted_missing[:10]:
                print(f"  - {field}: {count} chunks")
        else:
            print(f"  ✓ All required fields present")
        
        # Consistency
        print("\n🔄 CONSISTENCY CHECK")
        if self.stats.get("consistency_issues"):
            print(f"  ⚠️ {len(self.stats['consistency_issues'])} potential consistency issues:")
            for issue in self.stats["consistency_issues"][:5]:
                print(f"     - Subject '{issue['subject']}' ({issue['chunk_count']} chunks):")
                print(f"       Different 'usable_as' values: {', '.join(issue['different_usable_as'])}")
        else:
            print(f"  ✓ No major consistency issues detected")
        
        # Overall score
        print("\n" + "="*70)
        score = self._calculate_score()
        print(f"OVERALL ANNOTATION QUALITY SCORE: {score}%")
        if score >= 95:
            print("✅ EXCELLENT - Annotations are production-ready")
        elif score >= 85:
            print("✓ GOOD - Annotations are usable with minor caveats")
        elif score >= 70:
            print("⚠️ ACCEPTABLE - Review/refine before use")
        else:
            print("❌ POOR - Significant issues detected, review required")
        print("="*70 + "\n")
    
    def _calculate_score(self) -> float:
        """Calculate overall quality score 0-100."""
        if self.stats["total_chunks"] == 0:
            return 0.0
        
        # Annotation coverage (40%)
        coverage_pct = self.stats["annotated_chunks"] / self.stats["total_chunks"] * 100
        coverage_score = min(100, coverage_pct)
        
        # Schema integrity (40%)
        error_count = len(self.stats["schema_errors"])
        schema_score = max(0, 100 - (error_count / self.stats["total_chunks"] * 100))
        
        # Field completeness (20%)
        if self.stats["annotated_chunks"] > 0:
            total_missing = sum(self.stats["missing_fields"].values())
            expected_fields = self.stats["annotated_chunks"] * len(REQUIRED_LAYERS) * 3  # rough estimate
            field_score = max(0, 100 - (total_missing / expected_fields * 100))
        else:
            field_score = 0
        
        overall = (coverage_score * 0.4 + schema_score * 0.4 + field_score * 0.2)
        return round(overall, 1)


def main():
    validator = AnnotationValidator(ANNOTATIONS_FILE)
    
    if not validator.load_annotations():
        sys.exit(1)
    
    print("\n🔎 Running validation checks...")
    validator.validate_schema()
    validator.check_consistency()
    validator.generate_report()


if __name__ == "__main__":
    main()
