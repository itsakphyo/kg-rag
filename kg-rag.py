"""
Hybrid GraphRAG System
Combines vector similarity search with knowledge graph traversal for enhanced retrieval.
"""

import os
import re
import json
import asyncio
from typing import List, Dict, Any

from dotenv import load_dotenv
from neo4j import GraphDatabase

from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

from langchain_ollama import OllamaLLM, OllamaEmbeddings
from langchain_community.vectorstores import Neo4jVector
from langchain_core.documents import Document
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph

# ========================= CONFIGURATION =========================
load_dotenv()

# Neo4j Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "iambatman")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "test1")

# Model Configuration
EMBEDDING_MODEL = "nomic-embed-text"
GENERATION_MODEL = "llama3.2"
OLLAMA_API_BASE = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")

# ========================= PYDANTIC MODELS =========================

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class RetrievedDocument(BaseModel):
    doc_id: str
    text: str
    score: float

class RAGResponse(BaseModel):
    answer: str
    sources: List[RetrievedDocument]

class RAGContext(BaseModel):
    vector_store: Any
    top_k: int = 5

# ========================= NEO4J CONNECTION =========================

def get_neo4j_driver():
    """Initialize Neo4j driver with test database"""
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# ========================= VECTOR STORE OPERATIONS =========================

def ingest_documents_langchain(documents: List[Dict[str, Any]]) -> Neo4jVector:
    """Ingest text documents into Neo4j vector store."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_API_BASE)
    docs = [
        Document(
            page_content=d["text"],
            metadata={"doc_id": d["doc_id"], **d.get("metadata", {})}
        )
        for d in documents
    ]
    
    vector_store = Neo4jVector.from_documents(
        docs,
        embeddings,
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
        database=NEO4J_DATABASE,
        index_name="doc_embeddings",
        node_label="Document",
        text_node_property="text",
        embedding_node_property="embedding"
    )
    print("✅ Vector store created and indexed in test DB")
    return vector_store

def initialize_vector_store_or_ingest(docs):
    """Try to connect to existing vector index; if empty, rebuild it."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_API_BASE)
    
    try:
        store = Neo4jVector.from_existing_graph(
            embedding=embeddings,
            url=NEO4J_URI,
            username=NEO4J_USER,
            password=NEO4J_PASSWORD,
            database=NEO4J_DATABASE,
            index_name="doc_embeddings",
            node_label="Document",
            text_node_properties=["text"],
            embedding_node_property="embedding",
        )
        
        # Test if index has data
        test = store.similarity_search("test1", k=1)
        if not test:
            raise Exception("Empty index, need to ingest.")
        
        print("✅ Vector store initialized (test DB)")
        return store
        
    except Exception as e:
        print(f"⚠️ Rebuilding vector store: {e}")
        return ingest_documents_langchain(docs)

# ========================= KNOWLEDGE GRAPH OPERATIONS =========================

def get_embedding(text: str, embeddings_model: OllamaEmbeddings) -> List[float]:
    """Generate embedding for a given text."""
    return embeddings_model.embed_query(text)

async def extract_triples(text: str) -> List[Dict[str, str]]:
    """
    Extract subject-relation-object triples from text using LLM.
    Returns a list of triple dictionaries with 'subject', 'relation', and 'object' keys.
    """
    prompt = f"""
    Extract subject-relation-object triples from the text below.
    Respond ONLY in valid JSON array format like:
    [
      {{"subject": "Alice", "relation": "WORKS_AT", "object": "Acme Corp"}}
    ]
    Text: {text}
    """
    
    provider = OllamaProvider(base_url="http://localhost:11434/v1", api_key="dummy")
    model = OpenAIChatModel("llama3.2", provider=provider)
    agent = Agent(model)
    
    response = await agent.run(prompt)
    raw_output = str(response.output).strip()

    # Extract valid JSON array from LLM output
    match = re.search(r'\[.*\]', raw_output, re.DOTALL)
    if not match:
        print(f"⚠️ No valid JSON found. Raw output:\n{raw_output}")
        return []

    try:
        triples = json.loads(match.group(0))
        triples = [
            t for t in triples
            if t.get("subject") and t.get("object") and t.get("relation")
        ]
        print(f"✅ Extracted triples: {triples}")
        return triples
    except Exception as e:
        print(f"⚠️ JSON parsing error: {e}\nRaw:\n{match.group(0)}")
        return []

def create_entity_vector_index():
    """Create vector index for Entity nodes to enable embedding-based search."""
    driver = get_neo4j_driver()
    
    with driver.session(database=NEO4J_DATABASE) as session:
        # Create vector index on Entity nodes
        try:
            session.run("""
                CREATE VECTOR INDEX entity_embeddings IF NOT EXISTS
                FOR (e:Entity)
                ON e.embedding
                OPTIONS {indexConfig: {
                    `vector.dimensions`: 768,
                    `vector.similarity_function`: 'cosine'
                }}
            """)
            print("✅ Vector index created for Entity nodes")
        except Exception as e:
            print(f"⚠️ Vector index may already exist: {e}")
    
    driver.close()

def store_triples_in_neo4j(triples: List[Dict[str, str]]):
    """Store triples as nodes/edges in Neo4j with embeddings for semantic search."""
    driver = get_neo4j_driver()
    embeddings_model = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_API_BASE)
    
    with driver.session(database=NEO4J_DATABASE) as session:
        for t in triples:
            subj = t.get("subject")
            rel_type = t.get("relation")
            obj = t.get("object")
            
            if not subj or not obj or not rel_type:
                continue

            # Generate embeddings for subject, relation, and object
            subj_embedding = get_embedding(subj, embeddings_model)
            obj_embedding = get_embedding(obj, embeddings_model)
            rel_embedding = get_embedding(rel_type, embeddings_model)

            # Clean up relation names (replace spaces/symbols with underscores)
            rel_type_clean = re.sub(r"[^A-Za-z0-9_]", "_", rel_type.upper())

            # Create/update nodes with name AND embedding
            session.run(
                "MERGE (s:Entity {name: $subject}) SET s.embedding = $embedding",
                subject=subj,
                embedding=subj_embedding
            )
            session.run(
                "MERGE (o:Entity {name: $object}) SET o.embedding = $embedding",
                object=obj,
                embedding=obj_embedding
            )

            # Use dynamic relationship creation with APOC, store relation embedding
            query = """
            MATCH (s:Entity {name: $subject})
            MATCH (o:Entity {name: $object})
            WITH s, o
            CALL apoc.create.relationship(s, $rel_type, {
                relation_text: $rel_text,
                relation_embedding: $rel_embedding
            }, o)
            YIELD rel
            RETURN rel
            """
            session.run(
                query,
                subject=subj,
                object=obj,
                rel_type=rel_type_clean,
                rel_text=rel_type,
                rel_embedding=rel_embedding
            )
    
    driver.close()
    print("✅ Stored entities with embeddings")

# ========================= RETRIEVAL SETUP =========================

# Initialize Neo4j Graph and LLM for Cypher queries
graph = Neo4jGraph(
    url=NEO4J_URI,
    username=NEO4J_USER,
    password=NEO4J_PASSWORD,
    database=NEO4J_DATABASE,
)

llm_model = OllamaLLM(model="llama3.2", base_url="http://localhost:11434")

graph_chain = GraphCypherQAChain.from_llm(
    llm=llm_model,
    graph=graph,
    verbose=True,
    allow_dangerous_requests=True
)

# ========================= SEARCH =========================

def search_entities_by_embedding(query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
    """Search for entities using embedding similarity instead of text matching."""
    embeddings_model = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_API_BASE)
    query_embedding = get_embedding(query_text, embeddings_model)
    
    driver = get_neo4j_driver()
    results = []
    
    with driver.session(database=NEO4J_DATABASE) as session:
        # Use vector similarity search with db.index.vector.queryNodes
        cypher_query = """
        CALL db.index.vector.queryNodes('entity_embeddings', $top_k, $query_embedding)
        YIELD node, score
        RETURN node.name AS name, score
        ORDER BY score DESC
        """
        
        result = session.run(
            cypher_query,
            query_embedding=query_embedding,
            top_k=top_k
        )
        
        for record in result:
            results.append({
                "name": record["name"],
                "score": record["score"]
            })
    
    driver.close()
    return results

def get_entity_relationships_by_embedding(entity_name: str) -> List[Dict[str, Any]]:
    """Get all relationships for a given entity."""
    driver = get_neo4j_driver()
    relationships = []
    
    with driver.session(database=NEO4J_DATABASE) as session:
        # Get outgoing relationships
        query = """
        MATCH (e:Entity {name: $entity_name})-[r]->(target:Entity)
        RETURN e.name AS source, type(r) AS relation, target.name AS target,
               r.relation_text AS relation_text
        """
        result = session.run(query, entity_name=entity_name)
        
        for record in result:
            relationships.append({
                "source": record["source"],
                "relation": record["relation_text"] or record["relation"],
                "target": record["target"]
            })
    
    driver.close()
    return relationships

async def graph_traversal_search(vector_store: Neo4jVector, query: str, top_k: int = 5):
    """Perform both semantic (vector) and symbolic (graph) retrieval using embeddings."""
    print("Running embedding-based entity search...")
    
    # Search entities using embedding similarity
    entity_results = search_entities_by_embedding(query, top_k)
    print(f"Found {len(entity_results)} similar entities:")
    for ent in entity_results:
        print(f"  - {ent['name']} (score: {ent['score']:.4f})")
    
    # Get relationships for top entities
    graph_context = []
    for ent in entity_results[:3]:  # Top 3 entities
        relationships = get_entity_relationships_by_embedding(ent['name'])
        if relationships:
            graph_context.append(f"\nEntity: {ent['name']} (similarity: {ent['score']:.4f})")
            for rel in relationships:
                graph_context.append(f"  - {rel['source']} --[{rel['relation']}]--> {rel['target']}")
    
    # Also get document vector search
    print("\nRunning document vector search...")
    doc_results = vector_store.similarity_search(query, k=top_k)
    doc_texts = [doc.page_content for doc in doc_results]

    combined_context = "\n".join([
        "=== KNOWLEDGE GRAPH (Embedding-based Entity Search) ===",
        "\n".join(graph_context) if graph_context else "No relevant entities found",
        "\n=== DOCUMENT CONTEXT ===",
        "\n".join(doc_texts)
    ])

    print(combined_context)
    return combined_context

# ========================= RAG AGENT SETUP =========================

# Initialize Ollama provider and model for RAG
client = OllamaProvider(base_url="http://localhost:11434/v1", api_key="your-api-key")
model = OpenAIChatModel(GENERATION_MODEL, provider=client)

rag_agent = Agent(
    model,
    deps_type=RAGContext,
    system_prompt=(
        "You are a hybrid GraphRAG assistant. "
        "You use both symbolic knowledge (relations from a graph) "
        "and semantic embeddings (retrieved text) to answer accurately. "
        "Cite document IDs if available."
    ),
)

# ========================= RAG QUERY FUNCTIONS =========================

async def query_rag_agent(vector_store: Neo4jVector, query: str, top_k: int = 5) -> Dict[str, Any]:
    """Execute RAG query asynchronously with hybrid retrieval."""
    context = RAGContext(vector_store=vector_store, top_k=top_k)
    hybrid_context = await graph_traversal_search(vector_store, query, top_k)
    
    user_prompt = f"Question: {query}\n\nContext:\n{hybrid_context}\n\nAnswer clearly:"
    result = await rag_agent.run(user_prompt, deps=context)
    
    return {"answer": str(result)}

def query_rag(vector_store: Neo4jVector, query: str, top_k: int = 5) -> Dict[str, Any]:
    """Synchronous wrapper for RAG query."""
    return asyncio.run(query_rag_agent(vector_store, query, top_k))

# ========================= MAIN EXECUTION =========================

if __name__ == "__main__":
    # Sample documents
    docs = [
        {"doc_id": "doc1", "text": "Alice works as a data scientist at Acme Corp in San Francisco."},
        {"doc_id": "doc2", "text": "Bob is a product manager at Beta Ltd and previously worked at Acme Corp."},
        {"doc_id": "doc3", "text": "Acme Corp is headquartered in San Francisco and builds AI products."},
    ]

    # Step 1: Initialize Vector Store
    print("=" * 60)
    print("STEP 1: Initializing Vector Store")
    print("=" * 60)
    vector_store = initialize_vector_store_or_ingest(docs)

    # Step 2: Extract and Store Knowledge Graph Triples
    print("\n" + "=" * 60)
    print("STEP 2: Building Knowledge Graph with Embeddings")
    print("=" * 60)
    print("Extracting and storing triples...")
    
    all_triples = []
    for d in docs:
        triples = asyncio.run(extract_triples(d["text"]))
        all_triples.extend(triples)
    
    # Create vector index for entities
    create_entity_vector_index()
    
    # Store triples with embeddings
    store_triples_in_neo4j(all_triples)
    print(f"✅ Stored {len(all_triples)} triples with embeddings in Neo4j test DB.\n")

    # Step 3: Query the System
    print("=" * 60)
    print("STEP 3: Querying Hybrid RAG System")
    print("=" * 60)
    
    question = "Where does Alice work and what does Acme Corp do?"
    print(f"Question: {question}\n")
    
    response = query_rag(vector_store, question)
    
    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    print(response["answer"])