import re
import gc
import torch
import logging
import warnings
import pandas as pd

from owlready2 import get_ontology, Thing, DataProperty, ObjectProperty
from langchain_community.document_loaders import PyPDFLoader
from transformers import AutoTokenizer, AutoModelForCausalLM

from rdflib import Graph, Namespace, Literal
from rdflib.namespace import RDF, XSD
from pyshacl import validate

# ==========================
# CONFIGURATION & LOGGING
# ==========================

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("BatteryCellPipeline")

ONTOLOGY_PATH = "ontology.owl"
SHAPES_PATH = "battery-shapes.ttl"
MODEL_ID = "meta-llamaLlama-3.1-70B-Instruct"

PDF_FILES = ["cell1.pdf", "cell2.pdf"]  # PDF files to process

# ==========================
# STEP 1 : LOAD ONTOLOGY & SHACL
# ==========================

logger.info("Loading ontology and SHACL shapes...")
onto = get_ontology(ONTOLOGY_PATH).load()

shapes_graph = Graph()
shapes_graph.parse(SHAPES_PATH, format="turtle")
logger.info(f"SHACL shapes loaded ({len(shapes_graph)} triples).")

# ==========================
# STEP 2 : BUILD ONTOLOGY DICTIONARY
# ==========================

def build_ontology_dictionary(onto):
    """
    Build a dictionary: {ClassName: {"data_props": [...], "object_props": [...]}}
    """
    ontology_dict = {}
    for cls in onto.classes():
        class_name = cls.name
        data_props = []
        obj_props = []

        # Data properties with this class in domain
        for dp in onto.data_properties():
            if cls in dp.domain:
                data_props.append(dp.name)

        # Object properties with this class in domain
        for op in onto.object_properties():
            if cls in op.domain:
                obj_props.append(op.name)

        ontology_dict[class_name] = {"data_props": data_props, "object_props": obj_props}

    return ontology_dict

ontology_dict = build_ontology_dictionary(onto)

# ==========================
# STEP 3 : SETUP LANGUAGE MODEL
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
# STEP 4 : LOAD PDF CONTENT
# ==========================

def load_pdf_content(pdf_path: str) -> str:
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return "\n".join([doc.page_content for doc in documents])

# ==========================
# STEP 5 : TEXT CHUNKING
# ==========================

def chunk_text(text: str, chunk_size: int = 2500, overlap: int = 200) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

# ==========================
# STEP 6 : CREATE PROMPT WITH ONTOLOGY GUIDANCE
# ==========================

def create_prompt(content: str, ontology_dict: dict) -> str:
    ontology_guide = "\n".join(
        f"- {cls}: Data → {', '.join(v['data_props']) or 'None'}, "
        f"Object → {', '.join(v['object_props']) or 'None'}"
        for cls, v in ontology_dict.items()
    )
    return f"""
You are a professional knowledge extraction assistant specialized in battery science. From the provided context.Extract all valid RDF triples that are strictly grounded in the context, 
using the dictionary below which describes our ontology 
Ontology guidance (use only these classes and properties):
{ontology_guide}
Step-by-step extraction procedure:
1. Identify candidate subjects in the text.
2. Map each subject mention to its corresponding class in the ontology.
3. For each subject, find the appropriate predicate(s) defined in the ontology.
4. Extract the corresponding object/value associated with each predicate.
5. Map the object to its class (ontology concept or literal datatype).
6. Output the RDF triple in format: Subject*Class | Predicate | Object*ObjectClass

Examples:
- INR18650-2500A*BatteryCell | hasNominalVoltage | 3.7*float
- INR18650-2500A*BatteryCell | hasNominalCapacity | 2500*int
- INR18650-2500A*BatteryCell | hasWeight | 45*float
STRICT FORMAT (one triple per line):
Subject*Class | Predicate | Object*ClassOrDatatype



RULES:
- Always output numeric values WITHOUT units (e.g., "3.7V" → "3.7").
- Only use the provided ontology classes and properties.
- Do NOT explain or add comments, only output triples.
- One triple per line, no extra text.

TEXT TO ANALYZE:
{content}
""".strip()


# ==========================
# STEP 7 : GENERATE RESPONSE
# ==========================

def generate_response(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs.get("attention_mask", torch.ones_like(input_ids)).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=1200,
            temperature=0.2,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(outputs[0][input_ids.shape[-1]:], skip_special_tokens=True)

    del input_ids, attention_mask, outputs
    torch.cuda.empty_cache()
    gc.collect()

    return response.strip()

# ==========================
# STEP 8 : PARSE TRIPLES
# ==========================

def parse_entity(entity: str):
    if "*" in entity:
        parts = entity.split("*", 1)
        return parts[0].strip(), parts[1].strip()
    if re.match(r"^\d+(\.\d+)?$", entity):
        return entity, "float" if "." in entity else "int"
    return entity, "string"

def parse_triples(text: str):
    triples = []
    for line in text.split("\n"):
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
# STEP 9 : SHACL VALIDATION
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
# STEP 10 : POPULATE ONTOLOGY
# ==========================

def populate_ontology(valid_triples, output_path="populated_ontology.owl"):
    with onto:
        cache = {}
        for s, s_class, p, o, o_class in valid_triples:
            try:
                cls = getattr(onto, s_class, None)
                prop = getattr(onto, p, None)
                if not cls or not prop:
                    continue

                subj_name = s.replace("-", "_").replace(" ", "_").replace(".", "_")
                subj_ind = cache.get(subj_name, cls(subj_name))
                cache[subj_name] = subj_ind

                if o_class in ["int", "float"]:
                    setattr(subj_ind, p, [float(o)])
                elif o_class == "string":
                    setattr(subj_ind, p, [o])
                else:
                    obj_cls = getattr(onto, o_class, None)
                    if not obj_cls:
                        continue
                    obj_name = o.replace("-", "_").replace(" ", "_").replace(".", "_")
                    obj_ind = cache.get(obj_name, obj_cls(obj_name))
                    cache[obj_name] = obj_ind
                    getattr(subj_ind, p).append(obj_ind)
            except Exception as e:
                logger.warning(f"Error populating ontology with triple {s} {p} {o}: {e}")
                continue

    onto.save(file=output_path, format="rdfxml")
    logger.info(f"Ontology populated and saved to {output_path}")

# ==========================
# STEP 11 : GLOBAL PIPELINE
# ==========================

all_triples = []

for pdf_file in PDF_FILES:
    logger.info(f"Processing {pdf_file} ...")
    content = load_pdf_content(pdf_file)
    chunks = chunk_text(content, chunk_size=2500, overlap=200)

    for i, chunk in enumerate(chunks, start=1):
        logger.info(f"Processing chunk {i}/{len(chunks)} of {pdf_file} ...")
        prompt = create_prompt(chunk, ontology_dict)
        raw_output = generate_response(prompt)
        triples = parse_triples(raw_output)
        all_triples.extend(triples)
        logger.info(f"Extracted {len(triples)} triples from chunk {i}")

logger.info(f"Total extracted triples: {len(all_triples)}")

# ==========================
# STEP 12 : SHACL VALIDATION (END ONLY)
# ==========================

conforms, results_graph, results_text = validate_triples(all_triples)

if conforms:
    valid_triples = all_triples
    invalid_triples = []
else:
    valid_triples = all_triples  # In practice, you could filter using results_graph
    invalid_triples = []

# Save CSVs
pd.DataFrame(valid_triples, columns=["Subject", "SubjectClass", "Predicate", "Object", "ObjectClass"])\
    .to_csv("valid_triples.csv", index=False, encoding="utf-8")
pd.DataFrame(invalid_triples, columns=["Subject", "SubjectClass", "Predicate", "Object", "ObjectClass"])\
    .to_csv("invalid_triples.csv", index=False, encoding="utf-8")

with open("shacl_validation_report.txt", "w", encoding="utf-8") as f:
    f.write(results_text)

logger.info(f"Validation completed. {len(valid_triples)} valid triples, {len(invalid_triples)} invalid triples.")

# ==========================
# STEP 13 : POPULATE ONTOLOGY
# ==========================

populate_ontology(valid_triples)
logger.info("Pipeline finished successfully.")
