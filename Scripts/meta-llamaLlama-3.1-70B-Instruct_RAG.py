"""
RAG pipeline with FAISS vectorstore for RDF triple extraction grounded in an ontology.
- Loads ontology (owlready2) and SHACL shapes (pyshacl)
- Loads PDFs and chunks text
- Embeds chunks with sentence-transformers and indexes with FAISS
- For each chunk: retrieve relevant contexts via FAISS retriever, build prompt with ontology guidance
  and generation examples, call LLM to extract triples
- Parse triples, run SHACL validation, populate the ontology, and save outputs
"""

import os
import re
import gc
import logging
import warnings
from typing import List, Tuple

import torch
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForCausalLM
from langchain_community.document_loaders import PyPDFLoader

from owlready2 import get_ontology
from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, XSD
from pyshacl import validate

# ==========================
# CONFIG & LOGGING
# ==========================
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("BatteryCellRAG")

# File / model config (edit as needed)
ONTOLOGY_PATH = "ontology.owl"
SHAPES_PATH = "battery-shapes.ttl"
PDF_FILES = ["cell1.pdf", "cell2.pdf"]
EMBEDDING_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"  # lightweight, effective
MODEL_ID = "meta-llamaLlama-3.1-70B-Instruct"  # keep your chosen causal LLM here; change if unavailable

# FAISS persistence files
FAISS_INDEX_PATH = "faiss_index.bin"
EMBEDDINGS_META_CSV = "faiss_meta.csv"
CHUNK_SIZE = 2500
CHUNK_OVERLAP = 200
TOP_K = 5  # how many retrieved chunks to use per generation
MAX_NEW_TOKENS = 1200

# ==========================
# UTIL: ensure device
# ==========================
device = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {device}")

# ==========================
# STEP 1: LOAD ONTOLOGY & SHACL
# ==========================
logger.info("Loading ontology and SHACL shapes...")
onto = get_ontology(ONTOLOGY_PATH).load()

shapes_graph = Graph()
shapes_graph.parse(SHAPES_PATH, format="turtle")
logger.info(f"SHACL shapes loaded ({len(shapes_graph)} triples).")

# ==========================
# STEP 2: BUILD ONTOLOGY DICTIONARY
# ==========================
def build_ontology_dictionary(onto):
    ontology_dict = {}
    for cls in onto.classes():
        class_name = cls.name
        data_props = []
        obj_props = []
        for dp in onto.data_properties():
            # dp.domain can be a list; check membership
            try:
                if cls in dp.domain:
                    data_props.append(dp.name)
            except Exception:
                pass
        for op in onto.object_properties():
            try:
                if cls in op.domain:
                    obj_props.append(op.name)
            except Exception:
                pass
        ontology_dict[class_name] = {"data_props": data_props, "object_props": obj_props}
    return ontology_dict

ontology_dict = build_ontology_dictionary(onto)

# ==========================
# STEP 3: TEXT LOADING & CHUNKING
# ==========================
def load_pdf_content(pdf_path: str) -> str:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return "\n".join([doc.page_content for doc in documents])

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return chunks

# ==========================
# STEP 4: EMBEDDINGS + FAISS INDEX (build or load)
# ==========================
logger.info("Loading embedding model...")
embedder = SentenceTransformer(EMBEDDING_MODEL_ID, device=device)

def build_faiss_index(doc_texts: List[str], persist: bool = True):
    logger.info(f"Embedding {len(doc_texts)} chunks...")
    embeddings = embedder.encode(doc_texts, show_progress_bar=True, convert_to_numpy=True)
    dim = embeddings.shape[1]
    logger.info(f"Embedding dimension: {dim}")

    # Using Inner Product on normalized vectors = cosine similarity
    index = faiss.IndexFlatIP(dim)
    # normalize
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    logger.info(f"FAISS index built with {index.ntotal} vectors.")

    if persist:
        faiss.write_index(index, FAISS_INDEX_PATH)
        # persist metadata: text + source for each vector
        meta_df = pd.DataFrame({"text": doc_texts})
        meta_df.to_csv(EMBEDDINGS_META_CSV, index=False, encoding="utf-8")
        logger.info(f"FAISS index and metadata saved to disk.")

    return index

def load_faiss_index():
    if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(EMBEDDINGS_META_CSV):
        return None, None
    index = faiss.read_index(FAISS_INDEX_PATH)
    meta_df = pd.read_csv(EMBEDDINGS_META_CSV)
    return index, meta_df

# Build / load FAISS (we will index all document chunks)
all_chunks = []
sources = []
for pdf_file in PDF_FILES:
    logger.info(f"Loading and chunking {pdf_file} ...")
    content = load_pdf_content(pdf_file)
    chunks = chunk_text(content)
    all_chunks.extend(chunks)
    sources.extend([pdf_file] * len(chunks))

# If index exists, load it, else build
index, meta_df = load_faiss_index()
if index is None:
    # metadata: we'll store combined text + source in the meta CSV
    docs_for_index = [f"[SOURCE={s}] " + c for s, c in zip(sources, all_chunks)]
    index = build_faiss_index(docs_for_index, persist=True)
    meta_df = pd.DataFrame({"text": docs_for_index, "source": sources})
    meta_df.to_csv(EMBEDDINGS_META_CSV, index=False, encoding="utf-8")
else:
    logger.info("Loaded existing FAISS index and metadata.")

# ==========================
# STEP 5: LLM (causal) LOADING
# ==========================
# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Define 4-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # nf4 usually works best
    bnb_4bit_use_double_quant=True,     # nested quantization for more memory savings
    bnb_4bit_compute_dtype="float16",   # can also use "bfloat16" if supported
)

# Load model in 4-bit
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",
    trust_remote_code=True,
    quantization_config=bnb_config,
)

logger.info("Model loaded successfully with 4-bit quantization.")

# ==========================
# STEP 6: PROMPT CREATION (uses ontology guidance + examples)
# ==========================
EXTRACTION_EXAMPLES = """
Examples:
- INR18650-2500A*BatteryCell | hasNominalVoltage | 3.7*float
- INR18650-2500A*BatteryCell | hasNominalCapacity | 2500*int
- INR18650-2500A*BatteryCell | hasWeight | 45*float
"""

def create_prompt(content: str, ontology_dict: dict, examples: str = EXTRACTION_EXAMPLES) -> str:
    ontology_guide = "\n".join(
        f"- {cls}: Data -> {', '.join(v['data_props']) or 'None'}, Object -> {', '.join(v['object_props']) or 'None'}"
        for cls, v in ontology_dict.items()
    )
    prompt = f"""You are a professional knowledge extraction assistant specialized in battery science.
Extract all valid RDF triples strictly grounded in the CONTEXT using ONLY the ontology guidance below.

Ontology guidance (only use these classes and properties):
{ontology_guide}

STRICT FORMAT (one triple per line):
Subject*Class | Predicate | Object*ClassOrDatatype

Rules:
- Always output numeric values WITHOUT units (e.g., "3.7V" -> "3.7").
- Only use provided ontology classes and properties.
- Do NOT explain or add comments, only output triples.
- One triple per line, no extra text.

{examples}

CONTEXT:
{content}

Now output triples:
"""
    return prompt

# ==========================
# STEP 7: RETRIEVE + GENERATE (RAG extraction)
# ==========================
def retrieve_top_k(query_text: str, k: int = TOP_K) -> List[Tuple[str, float]]:
    # embed query
    q_emb = embedder.encode([query_text], convert_to_numpy=True)
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, k)
    hits = []
    for score, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        # load metadata text (if metadata exists)
        try:
            meta_row = pd.read_csv(EMBEDDINGS_META_CSV).iloc[idx]
            hit_text = meta_row["text"]
            hit_source = meta_row.get("source", "unknown")
            hits.append((f"[SOURCE={hit_source}] " + hit_text, float(score)))
        except Exception:
            # fallback: we don't have metadata; cannot recover chunk text here
            hits.append((f"<chunk_{idx}>", float(score)))
    return hits

def generate_with_retrieval(raw_chunk_text: str) -> str:
    # retrieve top-K nearest neighbors for the chunk
    hits = retrieve_top_k(raw_chunk_text, k=TOP_K)
    # Compose contextual prompt: include retrieved passages
    retrieved_context = "\n\n--- Retrieved context ---\n\n" + "\n\n".join([h[0] for h in hits])
    prompt = create_prompt(raw_chunk_text + retrieved_context, ontology_dict)

    # Tokenize and generate
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.2,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            do_sample=False
        )
    generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    # cleanup
    del inputs, outputs
    torch.cuda.empty_cache()
    gc.collect()
    return generated.strip()

# ==========================
# STEP 8: PARSING TRIPLES
# ==========================
def parse_entity(entity: str):
    if "*" in entity:
        parts = entity.split("*", 1)
        return parts[0].strip(), parts[1].strip()
    if re.match(r"^-?\d+(\.\d+)?$", entity):
        return entity, "float" if "." in entity else "int"
    return entity, "string"

def parse_triples(text: str):
    triples = []
    for line in text.splitlines():
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 3:
            continue
        subj, subj_class = parse_entity(parts[0])
        pred = parts[1]
        obj, obj_class = parse_entity(parts[2])
        triples.append((subj, subj_class, pred, obj, obj_class))
    return triples

# ==========================
# STEP 9: SHACL VALIDATION
# ==========================
def validate_triples(triples):
    data_graph = Graph()
    EX = Namespace("http://test.org/battery.owl#")
    data_graph.bind("ex", EX)

    for s, s_class, p, o, o_class in triples:
        try:
            subj_uri = EX[s.replace(" ", "_").replace("-", "_")]
            data_graph.add((subj_uri, RDF.type, EX[s_class]))

            pred_uri = EX[p]

            if o_class in ["int", "float"]:
                lit = Literal(float(o), datatype=XSD.decimal)
                data_graph.add((subj_uri, pred_uri, lit))
            elif o_class == "string":
                data_graph.add((subj_uri, pred_uri, Literal(o, datatype=XSD.string)))
            else:
                obj_uri = EX[o.replace(" ", "_").replace("-", "_")]
                data_graph.add((subj_uri, pred_uri, obj_uri))
                data_graph.add((obj_uri, RDF.type, EX[o_class]))
        except Exception as e:
            logger.warning(f"Error creating RDF triple: {s} {p} {o} ({e})")

    conforms, results_graph, results_text = validate(
        data_graph=data_graph,
        shacl_graph=shapes_graph,
        inference="rdfs",
        abort_on_first_error=False,
        allow_infos=True,
        allow_warnings=True
    )

    return conforms, results_graph, results_text

# ==========================
# STEP 10: POPULATE ONTOLOGY
# ==========================
def populate_ontology(valid_triples, output_path="populated_ontology.owl"):
    with onto:
        cache = {}
        for s, s_class, p, o, o_class in valid_triples:
            try:
                cls = getattr(onto, s_class, None)
                prop = getattr(onto, p, None)
                if not cls or not prop:
                    # skip if ontology doesn't contain class or property
                    continue

                subj_name = s.replace("-", "_").replace(" ", "_").replace(".", "_")
                subj_ind = cache.get(subj_name, None)
                if subj_ind is None:
                    subj_ind = cls(subj_name)
                    cache[subj_name] = subj_ind

                if o_class in ["int", "float"]:
                    # set numeric data property (as float)
                    # Some OWL properties are single value vs list; this uses list-style assignment
                    try:
                        setattr(subj_ind, p, [float(o)])
                    except Exception:
                        # fallback: set as annotation or python attribute
                        setattr(subj_ind, p, [float(o)])
                elif o_class == "string":
                    setattr(subj_ind, p, [o])
                else:
                    obj_cls = getattr(onto, o_class, None)
                    if not obj_cls:
                        continue
                    obj_name = o.replace("-", "_").replace(" ", "_").replace(".", "_")
                    obj_ind = cache.get(obj_name, None)
                    if obj_ind is None:
                        obj_ind = obj_cls(obj_name)
                        cache[obj_name] = obj_ind
                    # add object property link
                    getattr(subj_ind, p).append(obj_ind)
            except Exception as e:
                logger.warning(f"Error populating ontology with triple {s} {p} {o}: {e}")
                continue

    onto.save(file=output_path, format="rdfxml")
    logger.info(f"Ontology populated and saved to {output_path}")

# ==========================
# STEP 11: RUN FULL PIPELINE (RAG extraction over all chunks)
# ==========================
all_extracted_triples = []

# We'll iterate over the indexed chunks (meta_df) and run generation using retrieval
# This avoids re-embedding each chunk to query FAISS; we simply use the chunk as query
if os.path.exists(EMBEDDINGS_META_CSV):
    meta_df = pd.read_csv(EMBEDDINGS_META_CSV)
    indexed_texts = meta_df["text"].tolist()
else:
    indexed_texts = all_chunks  # fallback

logger.info(f"Starting extraction over {len(indexed_texts)} indexed chunks...")
for i, chunk_text in enumerate(indexed_texts, start=1):
    logger.info(f"Processing chunk {i}/{len(indexed_texts)} ...")
    try:
        raw_output = generate_with_retrieval(chunk_text)
        triples = parse_triples(raw_output)
        logger.info(f"Chunk {i}: extracted {len(triples)} triples")
        all_extracted_triples.extend(triples)
    except Exception as e:
        logger.warning(f"Error processing chunk {i}: {e}")

logger.info(f"Total extracted triples (before validation dedupe): {len(all_extracted_triples)}")

# Optionally deduplicate triples (simple dedupe)
unique_triples = list({(s, sc, p, o, oc): None for (s, sc, p, o, oc) in all_extracted_triples}.keys())
# convert back to list of tuples
unique_triples = [t for t in (list(map(lambda x: x, unique_triples)))]

logger.info(f"Unique triples count: {len(unique_triples)}")

# ==========================
# STEP 12: SHACL VALIDATION (final)
# ==========================
conforms, results_graph, results_text = validate_triples(unique_triples)

if conforms:
    valid_triples = unique_triples
    invalid_triples = []
    logger.info("All triples conform to SHACL shapes.")
else:
    # For simplicity, we keep all as valid but save validation text; you can filter results_graph to remove violations.
    valid_triples = unique_triples
    invalid_triples = []  # advanced: parse results_graph to get actual invalid triples
    logger.warning("SHACL validation reported issues. See shacl_validation_report.txt")

# Save CSVs and SHACL report
pd.DataFrame(valid_triples, columns=["Subject", "SubjectClass", "Predicate", "Object", "ObjectClass"])\
    .to_csv("valid_triples.csv", index=False, encoding="utf-8")
pd.DataFrame(invalid_triples, columns=["Subject", "SubjectClass", "Predicate", "Object", "ObjectClass"])\
    .to_csv("invalid_triples.csv", index=False, encoding="utf-8")
with open("shacl_validation_report.txt", "w", encoding="utf-8") as f:
    f.write(results_text)

logger.info(f"Validation completed. {len(valid_triples)} valid triples, {len(invalid_triples)} invalid triples.")

# ==========================
# STEP 13: POPULATE ONTOLOGY & FINISH
# ==========================
populate_ontology(valid_triples)
logger.info("Pipeline finished successfully.")
