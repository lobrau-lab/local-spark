# Privacy Policy — Draft v1.0

> **DRAFT FOR ATTORNEY REVIEW — NOT LEGAL ADVICE.**  
> Customize bracketed `[PLACEHOLDERS]` to match your actual website (e.g. Squarespace / Cawphe), cloud APIs, and analytics settings before publishing.

**Effective Date:** `[DATE]`  
**Operator:** `[TITAN OMEGA SYSTEMS, INC. / Cawphe / Owner Legal Name]`, Minnesota, United States ("**we**", "**us**")

---

## 1. Local-First Privacy Architecture
Our desktop and local agent software (**EVR-Universe**, **NOVA**, **Nova-Claw**, **Spark**) is architected to be **local-first**:
- Prompts, workspace files, SQLite WAL journals (`PEPStore`), content-addressed artifacts (`CAS`), offline Emergency Library edits, and local voice profiles (`~/.nova/voices/`) remain stored **on your own device** by default.
- Local inference on your own hardware (Apple Silicon MLX, `llama.cpp`, Ollama, CUDA) transmits **zero** prompt data to our servers.
- Local API keys and auth tokens (`~/.evr/auth_token`, `~/.nova/squarespace_token`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) are stored locally with restricted permissions (`0600`) and are never logged or transmitted to us.

## 2. Information Collected on Hosted Websites & Storefronts (e.g. Squarespace)
When you visit our public website or purchase products through our storefront (hosted on **Squarespace**):
- **Information You Provide:** Name, email address, billing/shipping address, order details, and support messages.
- **Payment Processing:** Payments are processed by third-party payment processors (e.g., Stripe / Squarespace Payments); we do not store full payment card numbers.
- **Standard Web Logs & Cookies:** IP address, browser type, device metadata, and essential session cookies managed by the hosting platform.

## 3. Opt-In Third-Party Cloud AI Providers
If you explicitly configure optional remote AI backends (e.g., OpenRouter, Google Gemini, OpenAI, Anthropic, xAI) or live web search (`/search`), the prompts or queries you send to those endpoints are transmitted directly from your machine to those third-party providers under **their** respective privacy policies and terms.

## 4. Telemetry & Metadata-Only Boundaries
When local telemetry is enabled on your own machine (`evrd`), tool completion events enforce a **metadata-only boundary** (recording timing, exit status, and SHA-256 hashes — rejecting raw `stdout`/`stderr` payloads). We do not collect hidden background telemetry from local installations without your explicit opt-in.

## 5. Voice & Audio Data
Local microphone recordings (VAD speech detection and WhisperKit/whisper.cpp transcription) are processed locally into temporary files that are deleted after transcription. Custom voice clone reference audio (`~/.nova/voices/`) stays exclusively on your device unless you manually export or share it.

## 6. How We Use Information & Data Retention
We use storefront and support information solely to fulfill orders, provide customer support, prevent fraud, and comply with legal obligations. We do **not** sell your personal information.

## 7. Your Privacy Rights (Including Minnesota & U.S. State Privacy Laws)
Depending on your jurisdiction (including the **Minnesota Consumer Data Privacy Act (MCDPA)**, CCPA/CPRA, and GDPR where applicable), you may request access to, correction of, portability of, or deletion of personal data we hold about you by contacting `[privacy@yourdomain.com]`. For local software data, you retain direct control to inspect, export, or delete local files at any time.

## 8. Children's Privacy
Our software and services are not directed to children under 13 (or 16 where applicable), and we do not knowingly collect personal information from children.

## 9. Contact
Privacy requests: `[privacy@yourdomain.com]` | `[Mailing Address, Minnesota, USA]`
