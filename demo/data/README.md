# Held-out personal workspace

The personal_workspace.json file is the local dataset for the practical agent demonstration. It
was authored on 2026-11-30, after model training and BFCL evaluation, and is not used by any
training or evaluation pipeline. Its contact details use the reserved .test domain and fictional demo
records.

This gives the demo a clean generalization test: the 0.8B model sees previously unseen schemas and
records at inference time and must decide whether to call calendar, task, expense, or contact
tools. Task additions are held in Streamlit session memory and never modify this file.

The personal_eval.jsonl file contains 24 labeled benchmark questions: 18 expected tool calls and
6 expected cloud fallbacks. The decontamination report scans the tool/data identifiers and every
benchmark query against V1/V2 train and validation plus BFCL v4 question files.
