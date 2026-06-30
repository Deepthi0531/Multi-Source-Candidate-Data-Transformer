"""
main.py
=======
Execution script to run the Multi-Source Candidate Data Transformer pipeline.
"""

import json
from pathlib import Path
from pipeline import run_pipeline
from models import RuntimeConfig, FieldSpec, SourceAuthorityMatrix

def main():
    print("🎬 Initializing End-to-End Candidate Data Transformer...")

    # 1. Define paths to your target files in the directory
    # Note: Replace these file names with the actual files extracted from data.7z
    source_files = [
        ("ats", Path("ats_source.json")),
        ("github", Path("github_source.json")),
        ("recruiter_csv", Path("recruiter_source.csv"))
    ]

    # Verify if files exist before streaming
    valid_sources = []
    for src_type, path in source_files:
        if path.exists():
            valid_sources.append((src_type, path))
            print(f"✔️ Found {src_type} data source: '{path}'")
        else:
            print(f"⚠️ Missing {src_type} data source file: '{path}' (Skipping)")

    if not valid_sources:
        print("\n❌ Error: No data source files found! Please make sure the data files extracted from 'data.7z' are in this folder.")
        return

    # 2. Define the Target Runtime Configuration Layout (The Required Twist)
    config = RuntimeConfig(
        fields=[
            FieldSpec(path="full_name", type="string", required=True),
            FieldSpec(path="primary_email", from_path="emails[0]", type="string", required=True),
            FieldSpec(path="phone", from_path="phones[0]", type="string", normalize="E164"),
            FieldSpec(path="skills", type="string[]", normalize="canonical")
        ],
        include_confidence=True,
        on_missing="null"
    )

    # 3. Instantiate the Matrix weights
    sam = SourceAuthorityMatrix()

    # 4. Trigger Orchestrator Ingestion stream
    print("\n🚀 Executing transformation stream engine mapping...")
    
    profiles_processed = 0
    for profile_output in run_pipeline(valid_sources, config, sam):
        profiles_processed += 1
        print(f"\n--- [🏆 Unified Candidate Profile #{profiles_processed}] ---")
        print(json.dumps(profile_output, indent=2))

    print(f"\n✅ Done! Successfully pipeline-processed {profiles_processed} candidate records.")

if __name__ == "__main__":
    main()