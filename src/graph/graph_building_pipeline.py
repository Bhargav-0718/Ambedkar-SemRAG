
"""Graph Building Pipeline.

Builds knowledge graph from entities and relationships.

Steps:
- Load entities and relationships
- Build graph structure
- Detect communities
- Generate community summaries
- Save graph
"""

import logging
import sys
import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import networkx as nx

from src.config import (
    CHUNKS_FILE,
    ENTITIES_FILE,
    RELATIONSHIPS_FILE,
    GRAPH_FILE,
    SUMMARY_MODEL,
    SUMMARY_TEMPERATURE,
    SUMMARY_MAX_TOKENS,
    COMMUNITY_DETECTION_RESOLUTION,
    GOOGLE_API_KEY,
    LOGS_DIR,
    ensure_directories,
)

try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    import community as community_louvain
    LOUVAIN_AVAILABLE = True
except ImportError:
    LOUVAIN_AVAILABLE = False

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOGS_DIR / "graph_building.log"),
    ],
)
logger = logging.getLogger("graph_building")
logging.getLogger("google_genai").setLevel(logging.WARNING)


class GraphBuilder:
    """Build knowledge graph from entities and chunks."""
    
    def __init__(self):
        self.graph = nx.Graph()
        self.entity_name_to_id = {}  # Map entity names to node IDs for exact matching
    
    def build_graph(
        self,
        chunks: List[Dict[str, Any]],
        entities: List[Dict[str, Any]],
        relationships: List[Dict[str, Any]]
    ) -> nx.Graph:
        """Build complete knowledge graph."""
        print("\nBuilding knowledge graph...")
        
        self.graph.clear()
        self.entity_name_to_id.clear()
        
        # Add chunk nodes
        self._add_chunk_nodes(chunks)
        
        # Add entity nodes
        self._add_entity_nodes(entities)
        
        # Add chunk-entity edges
        self._add_chunk_entity_edges(entities)
        
        # Add entity-entity edges
        self._add_entity_relationships(relationships)
        
        print(f"  [OK] Graph: {self.graph.number_of_nodes()} nodes, {self.graph.number_of_edges()} edges")
        
        return self.graph
    
    def _add_chunk_nodes(self, chunks: List[Dict[str, Any]]):
        """Add chunk nodes."""
        for chunk in chunks:
            chunk_id = chunk.get("chunk_id", "unknown")
            chunk_node_id = chunk_id if str(chunk_id).startswith("chunk_") else f"chunk_{chunk_id}"
            self.graph.add_node(
                chunk_node_id,
                node_type="chunk",
                chunk_id=chunk_id,
                text=chunk.get("text", "")[:500],  # Truncate for storage
                char_count=chunk.get("char_count", len(chunk.get("text", ""))),
            )
    
    def _add_entity_nodes(self, entities: List[Dict[str, Any]]):
        """Add entity nodes."""
        for i, entity in enumerate(entities):
            # Use entity_id from extraction if available, otherwise generate
            entity_id = entity.get("entity_id", f"entity_{entity.get('name', 'unknown')}_{entity.get('type', 'UNKNOWN')}_{i}")
            
            self.graph.add_node(
                entity_id,
                node_type="entity",
                entity_name=entity.get("name", ""),
                entity_type=entity.get("type", "UNKNOWN"),
                description=entity.get("description", ""),
                frequency=entity.get("frequency", 1),
                source_chunks=entity.get("source_chunks", []),
                entity_id=entity_id
            )
            
            # Build lookup map: normalize name for exact matching
            name_key = entity.get("name", "").lower().strip()
            self.entity_name_to_id[name_key] = entity_id
            
            # Also map alternative names if present
            for alt_name in entity.get("alternative_names", []):
                alt_key = alt_name.lower().strip()
                if alt_key not in self.entity_name_to_id:
                    self.entity_name_to_id[alt_key] = entity_id
    
    def _add_chunk_entity_edges(self, entities: List[Dict[str, Any]]):
        """Add edges between chunks and entities."""
        for i, entity in enumerate(entities):
            # Use exact entity_id from extraction
            entity_id = entity.get("entity_id", f"entity_{entity.get('name', 'unknown')}_{entity.get('type', 'UNKNOWN')}_{i}")

            source_chunks = list(entity.get("source_chunks", []) or [])
            if not source_chunks and entity.get("source_chunk"):
                source_chunks = [entity.get("source_chunk")]

            for chunk_id in source_chunks:
                chunk_node_id = chunk_id if str(chunk_id).startswith("chunk_") else f"chunk_{chunk_id}"
                if self.graph.has_node(chunk_node_id) and self.graph.has_node(entity_id):
                    self.graph.add_edge(
                        chunk_node_id,
                        entity_id,
                        edge_type="mentions",
                        weight=1.0
                    )
    
    def _add_entity_relationships(self, relationships: List[Dict[str, Any]]):
        """Add edges between related entities using exact name matching."""
        edge_count = 0
        skipped_count = 0
        
        for rel in relationships:
            source = rel.get("source", "").lower().strip()
            target = rel.get("target", "").lower().strip()
            relation = rel.get("relation", rel.get("relationship", "relates_to"))
            
            # Exact lookup using normalized names
            source_node_id = self.entity_name_to_id.get(source)
            target_node_id = self.entity_name_to_id.get(target)
            
            if source_node_id and target_node_id and source_node_id != target_node_id:
                # Check if edge already exists and merge if so
                if self.graph.has_edge(source_node_id, target_node_id):
                    # Add to existing edge metadata
                    edge_data = self.graph[source_node_id][target_node_id]
                    if "relationships" not in edge_data:
                        edge_data["relationships"] = []
                    edge_data["relationships"].append({
                        "type": relation,
                        "description": rel.get("description", ""),
                        "confidence": rel.get("confidence", "MEDIUM"),
                        "evidence": rel.get("evidence", ""),
                        "source_chunk": rel.get("source_chunk", "")
                    })
                else:
                    # Create new edge
                    self.graph.add_edge(
                        source_node_id,
                        target_node_id,
                        edge_type="relationship",
                        relationships=[{
                            "type": relation,
                            "description": rel.get("description", ""),
                            "confidence": rel.get("confidence", "MEDIUM"),
                            "evidence": rel.get("evidence", ""),
                            "source_chunk": rel.get("source_chunk", "")
                        }],
                        weight=1.0
                    )
                edge_count += 1
            else:
                skipped_count += 1
        
        if skipped_count > 0:
            logger.debug(f"Skipped {skipped_count} relationships due to missing entities")


class CommunityDetector:
    """Detect communities in knowledge graph."""
    
    def __init__(self, resolution: float = 1.0, min_community_size: int = 3):
        self.resolution = resolution
        self.min_community_size = min_community_size
    
    def detect_communities(self, graph: nx.Graph) -> Dict[int, List[str]]:
        """Detect communities using Louvain algorithm."""
        print("\nDetecting communities...")
        
        if LOUVAIN_AVAILABLE:
            partition = community_louvain.best_partition(graph, resolution=self.resolution)
            
            # Convert to dict of lists
            communities = {}
            for node, comm_id in partition.items():
                if comm_id not in communities:
                    communities[comm_id] = []
                communities[comm_id].append(node)
        else:
            # Fallback: connected components
            print("  ⚠️  Louvain not available, using connected components")
            components = nx.connected_components(graph)
            communities = {i: list(comp) for i, comp in enumerate(components)}
        
        # Filter small communities
        filtered = {
            cid: nodes for cid, nodes in communities.items()
            if len(nodes) >= self.min_community_size
        }
        
        print(f"  [OK] Detected {len(filtered)} communities (min size: {self.min_community_size})")
        
        return filtered
    
    def get_community_chunks(self, communities: Dict[int, List[str]]) -> Dict[int, List[str]]:
        """Extract chunk IDs for each community."""
        community_chunks = {}
        
        for comm_id, nodes in communities.items():
            chunks = [n for n in nodes if n.startswith("chunk_")]
            community_chunks[comm_id] = chunks
        
        return community_chunks
    
    def get_community_entities(self, communities: Dict[int, List[str]]) -> Dict[int, List[str]]:
        """Extract entity names for each community."""
        community_entities = {}
        
        for comm_id, nodes in communities.items():
            entities = [n for n in nodes if n.startswith("entity_")]
            community_entities[comm_id] = entities
        
        return community_entities


class CommunitySummarizer:
    """Generate summaries for communities."""
    
    def __init__(self):
        self.genai_client = genai.Client(api_key=GOOGLE_API_KEY)
    
    def summarize_community(
        self,
        community_id: int,
        chunk_nodes: List[str],
        entity_nodes: List[str],
        graph: nx.Graph
    ) -> str:
        """Generate summary for a community."""
        # Get chunk texts
        chunk_texts = []
        for node in chunk_nodes[:10]:  # Limit to first 10 chunks
            if graph.has_node(node):
                text = graph.nodes[node].get("text", "")
                if text:
                    chunk_texts.append(text[:200])  # Truncate
        
        # Get entity names
        entity_names = []
        for node in entity_nodes[:20]:  # Limit to first 20 entities
            if graph.has_node(node):
                name = graph.nodes[node].get("entity_name", "")
                if name:
                    entity_names.append(name)
        
        # Build prompt
        prompt = f"""Summarize this community from Dr. Ambedkar's writings.

Community contains {len(chunk_nodes)} text chunks and {len(entity_nodes)} entities.

Key entities: {', '.join(entity_names[:15])}

Sample texts:
{chr(10).join(f'- {text}' for text in chunk_texts[:5])}

Provide a concise 2-3 sentence summary capturing the main theme and key entities."""
        
        try:
            response = self.genai_client.models.generate_content(
                model=SUMMARY_MODEL,
                contents=prompt,
                config={
                    "temperature": SUMMARY_TEMPERATURE,
                    "max_output_tokens": SUMMARY_MAX_TOKENS,
                },
            )
            return response.text.strip()
        except Exception as exc:
            logger.error(f"Community {community_id} summary failed: {exc}")
            return f"Community {community_id}: {len(chunk_nodes)} chunks, {len(entity_nodes)} entities"
    
    def summarize_all_communities(
        self,
        communities: Dict[int, List[str]],
        graph: nx.Graph
    ) -> Dict[int, str]:
        """Generate summaries for all communities."""
        print("\nGenerating community summaries...")
        
        summaries = {}
        detector = CommunityDetector()
        
        chunk_communities = detector.get_community_chunks(communities)
        entity_communities = detector.get_community_entities(communities)
        
        for comm_id in list(communities.keys())[:50]:  # Limit to 50 communities
            chunks = chunk_communities.get(comm_id, [])
            entities = entity_communities.get(comm_id, [])
            
            if chunks:  # Only summarize if has chunks
                summary = self.summarize_community(comm_id, chunks, entities, graph)
                summaries[comm_id] = summary
        
        print(f"  [OK] Generated {len(summaries)} summaries")
        
        return summaries


def load_chunks(chunks_file: Path) -> List[Dict[str, Any]]:
    """Load chunks from JSON."""
    with open(chunks_file, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    return chunks


def load_entities(entities_file: Path) -> List[Dict[str, Any]]:
    """Load entities from JSON."""
    with open(entities_file, "r", encoding="utf-8") as f:
        entities = json.load(f)
    return entities


def load_relationships(relationships_file: Path) -> List[Dict[str, Any]]:
    """Load relationships from JSON."""
    with open(relationships_file, "r", encoding="utf-8") as f:
        relationships = json.load(f)
    return relationships


def save_graph_data(
    graph: nx.Graph,
    communities: Dict[int, List[str]],
    summaries: Dict[int, str],
    output_file: Path
):
    """Save graph, communities, and summaries."""
    # Save as pickle (for complete graph loading)
    data = {
        "graph": nx.node_link_data(graph),
        "communities": communities,
        "summaries": summaries,
        "stats": {
            "num_nodes": graph.number_of_nodes(),
            "num_edges": graph.number_of_edges(),
            "num_communities": len(communities),
        }
    }
    
    with open(output_file, "wb") as f:
        pickle.dump(data, f)
    
    print(f"  [OK] Saved graph pickle: {output_file}")
    
    # Save summaries as JSON
    summaries_file = output_file.parent / f"{output_file.stem}_summaries.json"
    summaries_data = {
        "timestamp": datetime.now().isoformat(),
        "num_communities": len(summaries),
        "summaries": {str(cid): summary for cid, summary in summaries.items()}
    }
    
    with open(summaries_file, "w", encoding="utf-8") as f:
        json.dump(summaries_data, f, indent=2, ensure_ascii=False)
    
    print(f"  [OK] Saved summaries JSON: {summaries_file}")
    
    # Save communities as JSON
    communities_file = output_file.parent / f"{output_file.stem}_communities.json"
    communities_data = {
        "timestamp": datetime.now().isoformat(),
        "num_communities": len(communities),
        "communities": {str(cid): nodes for cid, nodes in communities.items()}
    }
    
    with open(communities_file, "w", encoding="utf-8") as f:
        json.dump(communities_data, f, indent=2, ensure_ascii=False)
    
    print(f"  [OK] Saved communities JSON: {communities_file}")
    
    # Save graph statistics as JSON
    stats_file = output_file.parent / f"{output_file.stem}_stats.json"
    
    # Calculate additional statistics
    node_types = {}
    for node, attrs in graph.nodes(data=True):
        ntype = attrs.get("node_type", "unknown")
        node_types[ntype] = node_types.get(ntype, 0) + 1
    
    edge_types = {}
    for _, _, attrs in graph.edges(data=True):
        etype = attrs.get("edge_type", "unknown")
        edge_types[etype] = edge_types.get(etype, 0) + 1
    
    stats_data = {
        "timestamp": datetime.now().isoformat(),
        "nodes": {
            "total": graph.number_of_nodes(),
            "by_type": node_types
        },
        "edges": {
            "total": graph.number_of_edges(),
            "by_type": edge_types
        },
        "communities": {
            "total": len(communities),
            "sizes": {str(cid): len(nodes) for cid, nodes in communities.items()}
        }
    }
    
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats_data, f, indent=2, ensure_ascii=False)
    
    print(f"  [OK] Saved stats JSON: {stats_file}")


def build_graph():
    """Build SemRAG knowledge graph."""
    print("\n" + "="*70)
    print("SEMRAG - Graph Building")
    print("="*70)
    
    # Load data
    if not ENTITIES_FILE.exists():
        print(f" Entities file not found: {ENTITIES_FILE}")
        print("Run entity_extraction_pipeline.py first!")
        return None
    
    chunks = load_chunks(CHUNKS_FILE)
    entities = load_entities(ENTITIES_FILE)
    relationships = load_relationships(RELATIONSHIPS_FILE)
    
    print(f"Loaded: {len(chunks)} chunks, {len(entities)} entities, {len(relationships)} relationships")
    
    # Build graph
    builder = GraphBuilder()
    graph = builder.build_graph(chunks, entities, relationships)
    
    # Detect communities
    detector = CommunityDetector(resolution=COMMUNITY_DETECTION_RESOLUTION)
    communities = detector.detect_communities(graph)
    
    # Generate summaries
    summarizer = CommunitySummarizer()
    summaries = summarizer.summarize_all_communities(communities, graph)
    
    # Save
    save_graph_data(graph, communities, summaries, GRAPH_FILE)
    
    return {"graph": graph, "communities": communities, "summaries": summaries}





def main():
    """Run graph building pipeline."""
    ensure_directories()
    
    print("="*70)
    print("GRAPH BUILDING PIPELINE")
    print("="*70)
    
    # Build graph
    result = build_graph()
    
    # Summary
    print("\n" + "="*70)
    print("GRAPH BUILDING COMPLETE")
    print("="*70)
    
    if result:
        print(f"\nSemRAG Knowledge Graph:")
        print(f"  - {result['graph'].number_of_nodes()} nodes")
        print(f"  - {result['graph'].number_of_edges()} edges")
        print(f"  - {len(result['communities'])} communities")
    
    print("\nNext steps:")
    print("  1. Upload to Pinecone: python -m src.utils.upload_pinecone")
    print("  2. Test retrieval: python -m src.retrieval.retrieval_pipeline")


if __name__ == "__main__":
    main()
