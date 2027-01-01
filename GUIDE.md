# Relay lab guide

Use this like a code review. For each exercise, predict the outcome, run it on your own branch, then explain what would invalidate your prediction. The dataset and accounts are fictional.

## 1. Follow a question to its source

Ask “How quickly does express delivery arrive?” The API validates the bearer token, input and session. LangGraph checks for an order reference. With no order number the query goes through the policy path.

Start at [Index.search](relay/search.py). MiniLM turns each short policy into 384 numbers. Title and body are embedded together because the body of a short policy often leaves out the subject. Each section carries one stable ID. Splitting these already short sections could separate a number from its exception. The service stores normalized vectors. The dot product of two unit vectors equals cosine similarity. For a toy query [1, 0] and documents [0.8, 0.6] and [0, 1], the scores are 0.8 and 0. PostgreSQL's pgvector operator <=> gives cosine distance. Subtract that from one to report similarity.

The search is exact. Eight rows do not justify approximate nearest-neighbor indexes. At scale, measure p95 latency and recall against exact search before choosing HNSW parameters. The corpus key includes the encoder revision and the policy data, preventing stale chunks from participating after a change.

**Try it.** Temporarily change k to 1 and run the benchmark again. Add a question about an express delivery damaged on arrival. Decide which source should count before checking the ranking. Multi-policy questions expose the limits of the one-source answer contract.

## 2. Trace a model decision

Read [the prompts](relay/prompts.json), [the provider](relay/provider.py) and [the graph](relay/agent.py). A policy question produces an ordered list of up to three passages. The model receives IDs and bodies. It selects one ID and copies that passage or declines. The server verifies both fields and renders the approved text. The 0.22 similarity floor is a heuristic that can save an inference call. It is not a calibrated probability.

A response can quote an authentic source and still be wrong. “Do you deliver to Iceland?” may retrieve a shipping-time policy with a good vector score. That policy never names destinations. The correct answer is abstention. This distinction is why the evaluation includes unsupported questions.

**Try it.** Add a third prompt that requires evidence for every part of the question. Keep the same model and test cases. Compare correct source selection, unsupported answers and tokens. Reserve new questions for final evaluation. Do not discard failures. A larger prompt can increase cost even if the number of calls stays fixed.

## 3. Separate function calling from permission

Ask “Can I return R-1042?” The model selects check_return or lookup_order and supplies arguments matching a typed JSON schema. OpenAI may encode the arguments as a JSON string. Ollama may return an object. The adapter accepts either shape, rejects multiple calls, and validates the order format.

The server checks three independent conditions. The function must be on an allowlist. The ID must equal the literal order reference from the question. The order must belong to the authenticated customer. A valid-looking ID alone conveys no authority. The result is rendered deterministically, without a second model call. Asking about a return has no write effect.

**Try it.** Switch the customer credential to demo-other and repeat the question. The app must not return the product or delivery date. Inspect test_tool_restrictions for a model inventing a different ID. A malformed tool request is blocked even when a human could guess the intended action.

## 4. Walk through a contested return

R-1042 is inside the 30-day window. The customer can request review. R-1088 was delivered 43 days ago and is outside the window. The API independently rechecks eligibility during submission. The demonstration uses fixed age snapshots so these examples remain reproducible. A live service would compute age from verified timestamps and policy versions.

The order ID is a unique case key. Concurrent submissions converge on a single record. A decision uses a conditional SQL UPDATE that only matches a pending case. Two reviewers racing to close the same case cannot both succeed. The losing request gets HTTP 409. The reviewer must verify the item condition separately. No money moves and no stock changes.

**Try it.** Send two review submissions for R-1042 and inspect the reviewer queue. Close the case and resubmit. Explain why one permanent case per order is too restrictive for partial returns. Design an idempotency key for order lines and an audit table for appeals.

## 5. Measure memory, cache and spending

Redis holds three recent successful policy turns per identity and session for 15 minutes since the last write. Earlier turns can clarify a follow-up such as “Does that include weekends?” Only the latest earlier question is appended to the retrieval query for selected pronouns. The model sees up to three previous turns. Orders never enter the conversational cache.

A separate five-minute cache stores validated choices. Its key includes owner, model, provider, prompt, corpus, retrieved passages, history and current question. Repeat the same question in a new chat under the same customer. The first turn has empty history again and can reuse a verified choice. The UI reports a cache hit and zero new tokens. A different prompt or history should miss. Changing a mutable model tag under the same name may briefly reuse a prior answer.

**Try it.** Compare the fresh and cached calls. Provider totals are token counts, not invoices. For actual billing, record input and output separately and apply the prices for the selected account and model. The app caps output at 220 tokens and limits each turn to one logical model call. Provider retries can add network attempts.

## 6. Read a failed deployment

Run docker compose ps -a, then docker compose logs --tail 60 prepare api. The prepare job should exit with code 0 after loading the local model. If pgvector is unavailable, the API cannot initialize the policy index. If inference is unavailable after startup, /ready can still respond while /ask returns 503. Test both layers. The optional Langfuse span records status, provider, prompt version, latency, token count and cache use on completed requests. It is emitted at completion, so read latency_ms for elapsed service time.

**Try it.** Stop Ollama in the disposable demo and submit a fresh, uncached delivery question. Confirm that there is no switch to a paid provider. Restart Ollama and retry. In a real deployment, add dependency probes, error metrics, rate limits, secret rotation, account management, data retention controls and operational alerting.

## 7. Practice a Git change

Create a branch with `git switch -c improve/unsupported-questions`. Add two genuinely new evaluation cases. Write down the expected source or refusal before running them. Commit the cases separately from your prompt change. Open a pull request with the baseline, candidate results and one example that still fails. Review the CI checks and the diff before merging. A reviewer should be able to reproduce the result from the commit alone.
