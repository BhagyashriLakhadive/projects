# Document Onboarding Workflow Demo

## Project context

Independent metadata-only workflow inspired by client-onboarding and document-management work. This is not the confidential client portal or a production security solution. No actual PAN cards, identity documents, financial records, credentials or uploaded files are processed.

## Objective and workflow

Illustrate how fictitious client-owned document records can progress through review, with explicit state validation, a basic owner access check and in-memory audit events.

```mermaid
flowchart LR
 A[Draft] --> B[Submitted]
 B --> C[Under review]
 C --> D[Approved]
 C --> E[Rejected]
 E --> A
```

Clients create fictional records, submit their own draft and reopen rejected records. Reviewers can move submitted records into review and approve or reject. Incorrect state transitions and cross-client reads are rejected in the demo.

## Run

```sh
pip install -r ../requirements.txt
python demo.py
uvicorn app:app --reload
```

At the local API docs `http://127.0.0.1:8000/docs`, create a fictional metadata record:

```json
{"owner_id":"CLIENT-EXAMPLE-01","document_id":"DOC-EXAMPLE-01","document_type":"business_sample"}
```

Then POST `/documents/DOC-EXAMPLE-01/status` with:

```json
{"actor":"CLIENT-EXAMPLE-01","role":"client","new_status":"submitted"}
```

See [example_results.json](example_results.json) for the verified example workflow.

## Security limitations

This is an in-memory teaching prototype. Caller-supplied demo roles are **not authentication**; anyone who can call the example API could impersonate a reviewer. It has no persistent storage, encryption, file uploads, malware scanning, real access tokens, reviewer assignment or production audit integrity. Keep it local with fictitious data only.

A production version would need server-side authentication/authorization, per-client and reviewer access scopes, validated document storage and retention, encrypted storage/transport, immutable audit records, rate limiting, monitoring and security review. These features are not claimed by this example.
