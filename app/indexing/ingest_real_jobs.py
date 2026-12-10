
import csv
import json
import re

from collections import Counter
from pathlib import Path

from app.models.job import Job


# ==========================================
# CONFIGURATION
# ==========================================

INPUT_PATH = Path("data/raw/it_jobs.csv")

OUTPUT_PATH = Path("data/processed/real_jobs.json")

MINIMUM_RECORDS = 10_000


# ==========================================
# TECHNICAL SKILL DICTIONARY
# ==========================================

SKILL_KEYWORDS = [
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    ".NET",
    "PHP",
    "Ruby",
    "Go",
    "Rust",
    "Kotlin",
    "Swift",
    "Scala",
    "R",

    "React",
    "Angular",
    "Vue",
    "Next.js",
    "Node.js",
    "Django",
    "FastAPI",
    "Flask",
    "Spring",
    "Express.js",

    "HTML",
    "CSS",
    "Tailwind CSS",

    "SQL",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "Elasticsearch",
    "Cassandra",
    "DynamoDB",

    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "NLP",
    "Computer Vision",
    "Artificial Intelligence",
    "PyTorch",
    "TensorFlow",
    "Keras",
    "Scikit-learn",
    "Pandas",
    "NumPy",
    "Hugging Face",
    "Transformers",

    "AWS",
    "Azure",
    "Google Cloud",
    "Docker",
    "Kubernetes",
    "Terraform",
    "Jenkins",
    "Git",
    "Linux",
    "CI/CD",

    "Apache Spark",
    "Kafka",
    "Hadoop",
    "Airflow",
    "ETL",
    "Data Engineering",

    "REST API",
    "GraphQL",
    "Microservices",
    "Distributed Systems",
    "System Design",
    "Multithreading",

    "Selenium",
    "Pytest",
    "JUnit",
    "QA",
    "DevOps"
]


# ==========================================
# SKILL EXTRACTION
# ==========================================

def extract_skills(title, description, category=""):

    text = f"{title} {description} {category}".lower()

    detected = []

    for skill in SKILL_KEYWORDS:

        pattern = (
            r"(?<![a-z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-z0-9])"
        )

        if re.search(pattern, text):
            detected.append(skill)

    return sorted(set(detected), key=str.lower)


# ==========================================
# DATA NORMALIZATION
# ==========================================

def normalize_text(value):

    if value is None:
        return ""

    return " ".join(str(value).split()).strip()


def normalize_date(value):

    value = normalize_text(value)

    if not value:
        return None

    # Preserve the source date when it is ISO formatted.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return value

    return None


def transform_record(row):

    record_id = normalize_text(row.get("record_id"))

    title = normalize_text(row.get("job_title"))

    description = normalize_text(
        row.get("job_description")
    )

    company = normalize_text(
        row.get("company_name")
    )

    category = normalize_text(
        row.get("source_job_category")
    )

    posting_date = normalize_date(
        row.get("posting_date")
    )

    if not record_id:
        raise ValueError("Missing record_id")

    if not title:
        raise ValueError("Missing job title")

    if not description:
        raise ValueError("Missing job description")

    skills = extract_skills(
        title,
        description,
        category
    )

    job_data = {
        "job_id": record_id,
        "title": title,
        "company": company or "Not specified",
        "description": description,
        "skills": skills,
        "location": "Not specified",
        "experience_years": None,
        "employment_type": "Not specified",
        "salary_min": None,
        "salary_max": None,
        "created_at": posting_date,
        "updated_at": posting_date
    }

    # Validate against the existing Pydantic model.
    validated_job = Job.model_validate(job_data)

    return validated_job.model_dump(mode="json")


# ==========================================
# MAIN INGESTION PIPELINE
# ==========================================

def ingest_real_jobs():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_PATH}"
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("REAL JOB DATASET INGESTION")
    print("=" * 60)

    valid_jobs = []

    seen_ids = set()

    rejected_count = 0
    duplicate_count = 0
    missing_company_count = 0
    missing_category_count = 0
    missing_date_count = 0

    skill_frequency = Counter()

    with INPUT_PATH.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            try:

                record_id = normalize_text(
                    row.get("record_id")
                )

                if record_id in seen_ids:
                    duplicate_count += 1
                    continue

                job = transform_record(row)

                seen_ids.add(record_id)

                valid_jobs.append(job)

                if job["company"] == "Not specified":
                    missing_company_count += 1

                if not normalize_text(
                    row.get("source_job_category")
                ):
                    missing_category_count += 1

                if not job["created_at"]:
                    missing_date_count += 1

                skill_frequency.update(job["skills"])

            except Exception as exc:

                rejected_count += 1

                if rejected_count <= 10:
                    print(
                        f"Rejected record "
                        f"{row.get('record_id')}: {exc}"
                    )

    # Save validated records.
    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            valid_jobs,
            file,
            indent=2,
            ensure_ascii=False
        )

    # ======================================
    # REPORT
    # ======================================

    print("\n" + "=" * 60)
    print("INGESTION REPORT")
    print("=" * 60)

    print(f"Valid records       : {len(valid_jobs)}")
    print(f"Rejected records    : {rejected_count}")
    print(f"Duplicate records   : {duplicate_count}")

    print(f"Missing companies   : {missing_company_count}")
    print(f"Missing categories  : {missing_category_count}")
    print(f"Missing dates       : {missing_date_count}")

    print(
        f"Unique skills found : {len(skill_frequency)}"
    )

    print("\nTOP 20 EXTRACTED SKILLS")

    for skill, count in skill_frequency.most_common(20):
        print(f"{skill:<25} {count}")

    print("\nOutput:", OUTPUT_PATH)

    print(
        f"Output size: "
        f"{OUTPUT_PATH.stat().st_size / (1024 * 1024):.2f} MB"
    )

    if len(valid_jobs) < MINIMUM_RECORDS:
        raise RuntimeError(
            f"Expected at least {MINIMUM_RECORDS} valid jobs, "
            f"but obtained {len(valid_jobs)}"
        )

    print("\nDataset ingestion completed successfully!")


if __name__ == "__main__":
    ingest_real_jobs()
