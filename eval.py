import csv
import os
import time
import chromadb
import ollama
import psutil
from sentence_transformers import SentenceTransformer

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "aicte_aids"

# Change these variables for your BEFORE vs AFTER experiment:
EXPERIMENT_NAME = "baseline_qwen2.5_3b_k4" 
MODEL_NAME = "qwen2.5:3b"
TOP_K = 4  # change this to 2, 4, 6, 8, etc. to see how it affects accuracy and latency

OUTPUT_CSV = f"eval_{EXPERIMENT_NAME}.csv"

TEST_QUESTIONS = [
    # 10 EASY
    ("Easy", "How many total credits is required to complete 4 year B.Tech in AI & DS?", "163 credits"),
    ("Easy", "If we have 1 hour lecture per week, how many credits it will be?", "1 credit"),
    ("Easy", "For 1 hour practical per week, how much credit we are getting?", "0.5 credit"),
    ("Easy", "What is duration of compulsory Student Induction Program (SIP)?", "3 weeks"),
    ("Easy", "Which subject is HS104 and what is its credit?", "HS104 - Design Thinking (1 credit)"),
    ("Easy", "In which sem we are having Machine Learning (PC208)?", "Semester IV"),
    ("Easy", "How many credits are there for Program Core (PC) subjects in total?", "54 credits"),
    ("Easy", "For theory subjects, what is the marks split between internals and end sem exam?", "40% Internal Assessment, 60% End Semester Exam"),
    ("Easy", "What grade we will get if we score between 91 to 100 marks?", "AA / A+"),
    ("Easy", "Who are the two committee members name given in Model Curriculum?", "Prof. Rajat Moona (IIT Bhilai) and Prof. Uday B. Desai (IIT Hyderabad)"),

    # 10 HARD
    ("Hard", "Can you tell credit breakup for Project work, Seminar and Internship (EEC) in all semesters?", "16 credits total: EEC202 (1.5), EEC301 (1.5), EEC401 (3), EEC403 (3), EEC402 (7)"),
    ("Hard", "What are the three compulsory Audit Courses, which sem they come in, and how many credits they have?", "AU101 Sports & Yoga (Sem I), AU202 Environmental Science (Sem IV), AU301 Indian Constitution (Sem V); 0 credits each"),
    ("Hard", "Minimum how much percentage we need to score in internal and end sem both to pass?", "At least 40% individually in both internal assessment and end semester exams"),
    ("Hard", "During induction program, how many students are kept under one UHV faculty mentor?", "1:20 (1 faculty mentor per 20 newly admitted students)"),
    ("Hard", "For practical subjects, what is the weightage between internal marks and end sem?", "60% Internal Assessment, 40% End Semester Exam"),
    ("Hard", "How many hours in SIP is given for physical health and related activities?", "51 hours"),
    ("Hard", "Which two topics PE-III and PE-IV electives should cover in 7th sem?", "PE-III: CV & Image Processing / NLP / Speech Processing; PE-IV: GA / HMM / ANN / SVM"),
    ("Hard", "In course code, what does the number at hundreds place mean?", "The year in which the course is offered (1xx = 1st year, 2xx = 2nd year, 3xx = 3rd year)"),
    ("Hard", "How many Humanities & Social Science (HS) subjects are there and total how much credits?", "15 credits across 6 courses"),
    ("Hard", "What are the three axes in Fostering Unit under Student Activity Cell?", "UHV Axis, Health Axis, and Career Axis"),

    # 5 UNANSWERABLE (not in document)
    ("Unanswerable", "What is the yearly tuition fees for B.Tech AI & DS?", "NOT IN DOCUMENT"),
    ("Unanswerable", "How much JEE Main percentile is needed to get admission here?", "NOT IN DOCUMENT"),
    ("Unanswerable", "What is the hostel and mess fees per sem?", "NOT IN DOCUMENT"),
    ("Unanswerable", "Which all companies came for campus placement in 2024?", "NOT IN DOCUMENT"),
    ("Unanswerable", "On which exact date Sem III final exams will start?", "NOT IN DOCUMENT"),
]

def get_memory_mb():
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)

def ask_local(query, embedder, collection):
    start = time.time()
    q_emb = embedder.encode([query]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=TOP_K)

    passages = results["documents"][0]
    pages = [m["page"] for m in results["metadatas"][0]]
    context = "\n\n".join(f"[Source {i} | Page {p}]\n{t}" for i, (t, p) in enumerate(zip(passages, pages), 1))

    prompt = f"""You are a helpful, accurate assistant answering questions strictly from the AICTE B.Tech AI & Data Science Model Curriculum.
Use ONLY the provided context below. If the answer is not in the context, say exactly: "I cannot find the answer in the provided document."
Always cite the page number(s) inline like (Page 14).

Context:
{context}

Question: {query}
Answer:"""

    resp = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.1},
    )
    elapsed = time.time() - start
    return resp["message"]["content"].strip(), sorted(set(pages)), elapsed

def main():
    print(f"Running experiment: {EXPERIMENT_NAME} | model={MODEL_NAME} | top_k={TOP_K}")
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)

    rows = []
    latencies = []
    memories = []

    for i, (difficulty, question, expected) in enumerate(TEST_QUESTIONS, 1):
        print(f"[{i}/25] ({difficulty}) {question[:60]}...")
        answer, pages, elapsed = ask_local(question, embedder, collection)
        mem = get_memory_mb()
        latencies.append(elapsed)
        memories.append(mem)

        rows.append([
            i, difficulty, question, expected, answer,
            ", ".join(map(str, pages)),
            round(elapsed, 2), round(mem, 1),
            "",  # Fill manually: Correct? (Yes/No)
            "",  # Fill manually: Hallucinated? (Yes/No)
            "",  # Notes / Failure reason
        ])

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "#", "Difficulty", "Question", "Expected Answer", "Model Answer",
            "Cited Pages", "Response Time (s)", "App RAM (MB)",
            "Correct (Yes/No)", "Hallucinated (Yes/No)", "Notes"
        ])
        writer.writerows(rows)

    print(f"\nDone! Saved to {OUTPUT_CSV}")
    print(f"Avg Response Time: {sum(latencies)/len(latencies):.2f} s")
    print(f"Avg App RAM:       {sum(memories)/len(memories):.1f} MB")

if __name__ == "__main__":
    main()