"""
Patch for local_search.py to handle double-prefixed chunk IDs.
Apply this fix to get_entity_chunks method.
"""

def get_entity_chunks_fixed(self, entity_names):
    """Get chunk IDs that mention the given entities.
    
    Fixed version that handles both chunk_0001 and chunk_chunk_0001 formats.
    """
    chunk_ids = set()
    
    for entity_name in entity_names:
        # Find entity node
        entity_nodes = [n for n in self.graph.nodes() 
                      if n.startswith("entity_") and entity_name.lower() in n.lower()]
        
        for entity_node in entity_nodes:
            # Get connected chunk nodes
            neighbors = self.graph.neighbors(entity_node)
            for neighbor in neighbors:
                if neighbor.startswith("chunk_"):
                    # Normalize chunk ID: remove double "chunk_" prefix if present
                    if neighbor.startswith("chunk_chunk_"):
                        # Has double prefix - normalize to single prefix
                        normalized_id = neighbor.replace("chunk_chunk_", "chunk_")
                    else:
                        # Already correctly formatted
                        normalized_id = neighbor
                    
                    chunk_ids.add(normalized_id)
    
    return list(chunk_ids)
