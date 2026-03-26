"""
Pinecone Upload Pipeline.

Uploads both SemRAG indexes to Pinecone:
1. Standard SemRAG (ambedkar-semrag-standard)
2. Annotation-Enhanced SemRAG (ambedkar-semrag-annotated)

Creates embeddings for chunks and community summaries.
"""

import logging
import sys
import json
import pickle
from pathlib import Path
from typing import Dict, Any, List
from tqdm import tqdm

from src.config import (
    CHUNKS_FILE,
    ANNOTATIONS_FILE,
    GRAPH_FILE,
    GRAPH_ANNO_FILE,
    EMBEDDING_MODEL,
    EMBEDDING_DIMENSION,
    PINECONE_API_KEY,
    PINECONE_ENVIRONMENT,
    PINECONE_INDEX_STANDARD,
    PINECONE_INDEX_ANNOTATED,
    GOOGLE_API_KEY,
)

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    from pinecone import Pinecone, ServerlessSpec
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("pinecone_upload")


class PineconeUploader:
    """Upload SemRAG data to Pinecone."""
    
    def __init__(self, index_name: str, use_annotations: bool = False):
        """Initialize uploader.
        
        Args:
            index_name: Name of Pinecone index
            use_annotations: If True, include annotation metadata
        """
        if not PINECONE_AVAILABLE:
            raise RuntimeError("Pinecone client not installed. Run: pip install pinecone-client")
        
        self.index_name = index_name
        self.use_annotations = use_annotations
        
        # Initialize clients
        self.genai_client = genai.Client(api_key=GOOGLE_API_KEY)
        self.pc = Pinecone(api_key=PINECONE_API_KEY)
        
        # Create or connect to index
        self._setup_index()
    
    def _setup_index(self):
        """Create or connect to Pinecone index."""
        existing_indexes = [idx.name for idx in self.pc.list_indexes()]
        
        if self.index_name not in existing_indexes:
            print(f"Creating Pinecone index: {self.index_name}")
            self.pc.create_index(
                name=self.index_name,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region=PINECONE_ENVIRONMENT),
            )
        else:
            print(f"Using existing Pinecone index: {self.index_name}")
        
        self.index = self.pc.Index(self.index_name)
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts."""
        try:
            response = self.genai_client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
            )
            
            if hasattr(response, 'embeddings'):
                return [emb.values for emb in response.embeddings]
            else:
                return [response.embedding]
        except Exception as exc:
            logger.error(f"Embedding failed: {exc}")
            return [[0.0] * EMBEDDING_DIMENSION] * len(texts)
    
    def upload_chunks(self, chunks: List[Dict[str, Any]], graph_data: Dict[str, Any]):
        """Upload chunk vectors to Pinecone."""
        print(f"\nUploading {len(chunks)} chunks to Pinecone...")
        
        # Extract graph communities for metadata
        communities = graph_data.get("communities", {})
        summaries = graph_data.get("summaries", {})
        
        # Create chunk-to-community mapping
        chunk_to_community = {}
        for comm_id, nodes in communities.items():
            for node in nodes:
                if node.startswith("chunk_"):
                    chunk_to_community[node] = comm_id
        
        # Process in batches
        batch_size = 100
        for i in tqdm(range(0, len(chunks), batch_size), desc="Uploading chunks"):
            batch = chunks[i:i+batch_size]
            
            # Prepare batch
            texts = [chunk.get("text", "") for chunk in batch]
            chunk_ids = [chunk.get("chunk_id", f"chunk_{i+j}") for j, chunk in enumerate(batch)]
            
            # Generate embeddings
            embeddings = self.embed_texts(texts)
            
            # Prepare vectors
            vectors = []
            for j, (chunk_id, embedding, chunk) in enumerate(zip(chunk_ids, embeddings, batch)):
                # Find community
                node_id = f"chunk_{chunk_id}"
                comm_id = chunk_to_community.get(node_id)
                
                # Build metadata
                metadata = {
                    "chunk_id": chunk_id,
                    "text": chunk.get("text", "")[:1000],  # Pinecone metadata limit
                    "char_count": chunk.get("char_count", 0),
                    "type": "chunk",
                }
                
                if comm_id is not None:
                    metadata["community_id"] = int(comm_id)
                    metadata["community_summary"] = summaries.get(comm_id, "")[:500]
                
                # Add annotations if available
                if self.use_annotations and "annotations" in chunk:
                    ann = chunk["annotations"]
                    if isinstance(ann, dict):
                        # Add key annotation metadata
                        if "layer_a_ontological" in ann:
                            metadata["primary_subject"] = ann["layer_a_ontological"].get("primary_subject", "")
                        if "layer_c_ideological" in ann:
                            metadata["ideology"] = ann["layer_c_ideological"].get("primary_compatibility", "")
                        if "layer_d_political" in ann:
                            metadata["political_utility"] = ann["layer_d_political"].get("usable_as", "")
                
                vectors.append({
                    "id": f"chunk_{chunk_id}",
                    "values": embedding,
                    "metadata": metadata,
                })
            
            # Upload batch
            if vectors:
                self.index.upsert(vectors=vectors)
        
        print(f"  ✓ Uploaded {len(chunks)} chunks")
    
    def upload_community_summaries(self, graph_data: Dict[str, Any]):
        """Upload community summary vectors to Pinecone."""
        communities = graph_data.get("communities", {})
        summaries = graph_data.get("summaries", {})
        
        if not summaries:
            print("  ⚠️  No community summaries to upload")
            return
        
        print(f"\nUploading {len(summaries)} community summaries to Pinecone...")
        
        # Prepare summaries
        summary_texts = []
        summary_ids = []
        summary_metadata = []
        
        for comm_id, summary in summaries.items():
            summary_texts.append(summary)
            summary_ids.append(f"community_{comm_id}")
            
            # Count chunks/entities in community
            nodes = communities.get(comm_id, [])
            num_chunks = len([n for n in nodes if n.startswith("chunk_")])
            num_entities = len([n for n in nodes if n.startswith("entity_")])
            
            summary_metadata.append({
                "community_id": int(comm_id),
                "summary": summary[:1000],
                "num_chunks": num_chunks,
                "num_entities": num_entities,
                "type": "community_summary",
            })
        
        # Generate embeddings
        embeddings = self.embed_texts(summary_texts)
        
        # Prepare vectors
        vectors = [
            {
                "id": sid,
                "values": embedding,
                "metadata": metadata,
            }
            for sid, embedding, metadata in zip(summary_ids, embeddings, summary_metadata)
        ]
        
        # Upload
        self.index.upsert(vectors=vectors)
        
        print(f"  ✓ Uploaded {len(summaries)} community summaries")
    
    def get_index_stats(self) -> Dict[str, Any]:
        """Get Pinecone index statistics."""
        stats = self.index.describe_index_stats()
        return {
            "total_vectors": stats.total_vector_count,
            "dimension": stats.dimension,
            "index_fullness": stats.index_fullness,
        }


def load_chunks(chunks_file: Path) -> List[Dict[str, Any]]:
    """Load chunks from JSON."""
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks


def load_graph_data(graph_file: Path) -> Dict[str, Any]:
    """Load graph data from pickle."""
    with open(graph_file, "rb") as f:
        return pickle.load(f)


def upload_standard_semrag():
    """Upload standard SemRAG to Pinecone."""
    print("\n" + "="*70)
    print("STANDARD SEMRAG - Pinecone Upload")
    print("="*70)
    
    # Load data
    if not GRAPH_FILE.exists():
        print(f"❌ Graph file not found: {GRAPH_FILE}")
        print("Run graph_building_pipeline.py first!")
        return None
    
    chunks = load_chunks(CHUNKS_FILE)
    graph_data = load_graph_data(GRAPH_FILE)
    
    print(f"Loaded: {len(chunks)} chunks, {len(graph_data.get('communities', {}))} communities")
    
    # Upload
    uploader = PineconeUploader(PINECONE_INDEX_STANDARD, use_annotations=False)
    uploader.upload_chunks(chunks, graph_data)
    uploader.upload_community_summaries(graph_data)
    
    # Stats
    stats = uploader.get_index_stats()
    print(f"\n✓ Index stats: {stats['total_vectors']} vectors")
    
    return stats


def upload_annotated_semrag():
    """Upload annotation-enhanced SemRAG to Pinecone."""
    print("\n" + "="*70)
    print("ANNOTATION-ENHANCED SEMRAG - Pinecone Upload")
    print("="*70)
    
    # Load data
    if not GRAPH_ANNO_FILE.exists():
        print(f"❌ Graph file not found: {GRAPH_ANNO_FILE}")
        print("Run graph_building_pipeline.py first!")
        return None
    
    chunks = load_chunks(ANNOTATIONS_FILE)
    graph_data = load_graph_data(GRAPH_ANNO_FILE)
    
    print(f"Loaded: {len(chunks)} chunks, {len(graph_data.get('communities', {}))} communities")
    
    # Upload
    uploader = PineconeUploader(PINECONE_INDEX_ANNOTATED, use_annotations=True)
    uploader.upload_chunks(chunks, graph_data)
    uploader.upload_community_summaries(graph_data)
    
    # Stats
    stats = uploader.get_index_stats()
    print(f"\n✓ Index stats: {stats['total_vectors']} vectors")
    
    return stats


def main():
    """Run Pinecone upload for both SemRAGs."""
    if not PINECONE_API_KEY:
        print("❌ PINECONE_API_KEY not set")
        print("Set it in .env file or environment variable")
        return
    
    print("="*70)
    print("DUAL PINECONE UPLOAD PIPELINE")
    print("="*70)
    
    # Upload both
    standard_stats = upload_standard_semrag()
    annotated_stats = upload_annotated_semrag()
    
    # Summary
    print("\n" + "="*70)
    print("PINECONE UPLOAD COMPLETE")
    print("="*70)
    
    if standard_stats:
        print(f"\nStandard SemRAG ({PINECONE_INDEX_STANDARD}):")
        print(f"  - {standard_stats['total_vectors']} vectors")
    
    if annotated_stats:
        print(f"\nAnnotation-Enhanced SemRAG ({PINECONE_INDEX_ANNOTATED}):")
        print(f"  - {annotated_stats['total_vectors']} vectors")
    
    print("\nNext step:")
    print("  - Compare performance: python compare_semrags.py")


if __name__ == "__main__":
    main()
