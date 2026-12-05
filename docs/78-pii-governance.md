# Lesson 78: Personal data and data governance

**Code:** [`fde/pii.py`](../hermes_lite/fde/pii.py), `hermes-lite fde redact` · **Tests:** `tests/test_fde.py`

In every enterprise deal, someone from security or legal asks: **"Where does our customers' data
go?"** Until you have a precise answer, the project doesn't move. This lesson covers the answers:
keeping personal data away from the model when you can, controlling where it goes when you can't,
and the vocabulary to discuss it with a security team.

Lesson 49 built the detector and pseudonymiser (`guardrails.find_pii`, `Pseudonymizer`), and lesson 66
measured what a fine-tuned model memorises. `fde/pii.py` reuses lesson 49's checksums and adds what an
engagement needs: the customer's own identifiers and names, dates of birth from context, counts for
the data memo, and a wrapper that pseudonymises every model call in a workflow. Most of this lesson,
though, is about governance: the questions you'll be asked, and the answers.

## Know what you're holding

**PII** (personally identifiable information) is anything that identifies a person: names, emails,
phone numbers, addresses, government IDs (SSN, passport), financial identifiers (card numbers,
IBANs), dates of birth, IP addresses, and combinations ("a 47-year-old in ZIP 04101 with a 2023
Subaru" can identify someone). Some categories carry extra rules:

| category | examples | regime (examples, not legal advice) |
|---|---|---|
| health | diagnoses, treatments | HIPAA (US): needs a BAA with every vendor that touches it |
| payment cards | card numbers | PCI DSS: keep them out of your systems entirely if you can |
| EU/UK residents' data | anything personal | GDPR: lawful basis, data minimisation, residency, rights to erasure |
| financial | account numbers, credit data | GLBA (US), sector regulators |

You don't need to be a lawyer. You need to know which of these apply, ask the customer's privacy
team early, and design so the answers are easy.

## Pattern 1: don't send it (pseudonymisation)

Many workflows don't need the actual values for the model to do its job. Replace them with tokens,
call the model, and restore the tokens in the output:

```bash
hermes-lite fde redact ~/harbor/inbox/FNOL-001.txt --names "Maria Okafor"
```
<!-- result: lesson78 | synthetic -->
> **Synthetic data.** FNOL-001 is a generated email from the fictional Harbor Mutual case.

```
From: <EMAIL_1>
...
I was rear-ended at a stop light on Oct 30, 2026. Policy HM-2041187. ... Body shop estimate is $3,250.00.
Please call me at <PHONE_1>.

<PERSON_1>

found: EMAIL x2, PHONE x1, PERSON x1
```
<!-- /result -->

`Pseudonymizer` gives the **same token to the same value** within a scope, so the model can still
reason across messages ("the customer in email 1 is the one in email 3"), and `restore` swaps the
real values back for the user who's allowed to see them:

```python
ps = Pseudonymizer(known_terms=crm_names)            # one instance per conversation or batch
reply = redacting_chat(client, model, messages, ps)  # the provider sees only <PERSON_1>, <PHONE_1>...
```

`test_redacting_chat_keeps_pii_away_from_the_provider` checks the request body that reached the
(fake) provider: no name, no phone, no email; and the reply comes back with the real values.

### Detection: validate, don't guess

`find_pii` combines patterns with **validation**, which is what makes it usable on real text:

- **Cards**: 13-19 digits that pass the **Luhn checksum**. Without it, every order number and
  tracking ID is a "card".
- **IBANs**: the **mod-97** check. **SSNs**: area not 000, 666 or 9xx; group not 00.
- **IPv4**: each octet ≤ 255. **DOB**: a date after "DOB:", "born", "date of birth".
- **Names**: regexes can't find names reliably. Use what the customer already knows: names from the
  CRM or policy system passed as `known_terms`. Add a named-entity model (spaCy, Microsoft Presidio)
  when that isn't enough.

Measure it like any classifier, on a labelled sample of *the customer's* text: **recall matters most**.
A missed name is a data leak; an over-redacted order number is a small accuracy cost.

### When you can't pseudonymise

Sometimes the model needs the real value: extracting a phone number (lesson 80), drafting a letter
addressed to the customer. Then redact selectively (`Pseudonymizer(kinds={"EMAIL", "CARD", "SSN"})`
keeps phones; `hermes-lite fde extract --redact` does exactly that), and rely on pattern 2.

## Pattern 2: control where it goes

When data must reach a model, the questions become contractual and architectural:

| question | good answers |
|---|---|
| Is our data used for training? | No: enterprise API terms exclude it; get it in the contract |
| How long is it retained? | Zero data retention (ZDR) agreements, or a defined window for abuse monitoring |
| Where is it processed? | A specific region (data residency): EU-only, US-only |
| Whose infrastructure? | The model via the customer's own cloud account (Azure OpenAI, AWS Bedrock, Google Vertex) so data stays in their tenant; or self-hosted (lesson 41) |
| Who can see it on our side? | Named roles, least privilege, access logged (lesson 83) |

The strongest position for regulated customers is usually: model access through **their** cloud
account in **their** region, your software deployed in **their** VPC (lesson 82), and no copy of
their data in your systems at all.

## Pattern 3: minimise and expire

- **Collect less**: don't log full prompts by default; log redacted ones (lesson 22's `redact`, this
  lesson's pseudonymizer) or hashes (lesson 83).
- **Restrict columns**: the SQL tool's `blocked_columns` keeps SSNs out of the agent entirely (lesson 79).
- **Expire it**: retention periods for sessions, traces and caches (the semantic cache from lesson
  26 is a copy of user data too). Make deletion possible: GDPR erasure requests mean "delete
  everything about this person", including vector indexes and fine-tuning sets.

## The data flow diagram

Security reviews start with a diagram. Draw every hop personal data takes:

```
 claimant email ──> Harbor mailbox ──> intake service (Harbor VPC) ──redact──> model endpoint
                                          │                                  (Azure OpenAI, Harbor tenant, East US)
                                          ├──> claims DB (read-only replica)
                                          ├──> audit log (hashes only, 7-year retention)
                                          └──> handler UI (SSO, role: intake)
```

For each arrow: what data, encrypted in transit? For each box: who has access, retained how long,
which region? If you can't answer for a box, that's your next task.

## Interview questions

1. A hospital wants an assistant that summarises patient notes. What do you need to know and put in
   place before touching any data?
2. Why does card detection need a checksum? What else would you validate?
3. Pseudonymisation vs anonymisation: what's the difference, and why does it matter under GDPR?
4. The customer says "no data may leave our cloud tenant". How do you still use a frontier model?
5. How would you measure whether your PII redaction is good enough?

## Exercises

1. Add a `POSTCODE` detector for US ZIP codes that only fires after an address-like context, and
   measure how many false positives it produces on the Harbor inbox without the context rule.
2. Label PII in all 12 Harbor emails by hand, run `find_pii` with and without the CRM names
   (`known_terms`), and compute recall per kind.
3. Make `Pseudonymizer` persistable: save and load the mapping encrypted with a key from the
   environment (`cryptography`'s Fernet), so a long-running case can be restored later.
4. Draw the data flow diagram for your Harbor deployment and list the open questions.

Next: [Lesson 79: Agents over customer databases](79-sql-on-customer-data.md)
