"""
Stage 1 - Synthetic dataset generator
======================================
Generates 150 realistic resolved support tickets for a PointClickCare-style
healthcare tech support team and writes them to data/tickets.json.

Design goal: the data is NOT uniform noise. It is built from "clusters" of
genuinely similar tickets (e.g. ~9 variations of "OAuth token expiry"), each
with slightly different client wording and log lines. This gives the semantic
retrieval engine in Stage 2 something meaningful to find - similar tickets
should land near each other in embedding space.

Run:  python generate_dataset.py
"""

import json
import os
import random
from datetime import datetime, timedelta

# Fixed seed -> reproducible dataset (so a demo looks the same each run).
random.seed(42)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

START_DATE = datetime(2024, 11, 1)
END_DATE = datetime(2026, 5, 1)


def random_date():
    """A random resolved_date between START_DATE and END_DATE (ISO yyyy-mm-dd)."""
    delta_days = (END_DATE - START_DATE).days
    d = START_DATE + timedelta(days=random.randint(0, delta_days))
    return d.strftime("%Y-%m-%d")


def pick(options):
    return random.choice(options)


# ---------------------------------------------------------------------------
# Cluster definitions
# ---------------------------------------------------------------------------
# Each cluster is a "family" of similar tickets. We define:
#   - category            : the fixed category label for the family
#   - count               : how many ticket variations to generate
#   - descriptions        : pool of problem_description templates (with noise)
#   - logs                : pool of log_snippet templates
#   - root_cause          : the single canonical root cause for the family
#   - steps               : the canonical resolution steps for the family
# We sample with replacement and add small randomized noise (client names,
# timestamps, integration IDs) so no two tickets read identically.

CLINIC_NAMES = [
    "Maple Ridge LTC", "Bayview Care Centre", "Cedar Grove Nursing",
    "Sunrise Senior Living", "Lakeshore Manor", "Pinecrest Health",
    "Willowbrook Residence", "Northgate Care", "Riverside Long-Term Care",
    "Heritage Pointe",
]

PARTNER_NAMES = [
    "PharmConnect", "LabLink", "MedDispense", "CareBridge HIE",
    "RxGateway", "VitalsSync", "ClaimRoute", "EHR-Connect",
]


def _ts():
    """A fake but plausible log timestamp."""
    h = random.randint(0, 23)
    m = random.randint(0, 59)
    s = random.randint(0, 59)
    return f"2026-0{random.randint(1,5)}-{random.randint(10,28)} {h:02d}:{m:02d}:{s:02d}"


def _clinic():
    return pick(CLINIC_NAMES)


def _partner():
    return pick(PARTNER_NAMES)


# Each entry: (category, count, build_fn)
# build_fn() returns (problem_description, log_snippet, root_cause, steps)

def cluster_oauth_expiry():
    clinic = _clinic()
    desc = pick([
        f"Users at {clinic} keep getting logged out after a few minutes and have to sign in again. "
        f"It started this morning and is affecting the whole nursing station. The error mentions an expired token.",
        f"Clinicians report that the app suddenly says their session is invalid mid-charting. "
        f"They log back in and it happens again 30-40 minutes later. Very disruptive during med pass.",
        f"We are seeing repeated 'token expired' messages when staff try to open resident records. "
        f"Re-authenticating works briefly then fails again. Single sign-on is configured through their IdP.",
        f"Intermittent forced logouts across {clinic}. Users say it logs them out 'randomly' but it looks like it lines up "
        f"with about an hour of activity. Refresh doesn't seem to be working.",
    ])
    log = pick([
        f"{_ts()} ERROR auth.oauth - access_token expired at exp=1716240000, now=1716243600\n"
        f"{_ts()} WARN  auth.refresh - refresh_token request returned 400 invalid_grant\n"
        f"{_ts()} INFO  auth.session - terminating session for user nurse_jdoe",
        f"{_ts()} WARN  oidc.validate - JWT validation failed: token is expired\n"
        f"{_ts()} ERROR oauth.refresh - refresh attempt failed, no valid refresh_token in store\n"
        f"{_ts()} INFO  session.mgr - forcing re-auth",
        f"{_ts()} ERROR TokenValidator - exp claim 1716240000 < current time; rejecting bearer token\n"
        f"{_ts()} DEBUG RefreshService - refresh_token grant_type returned HTTP 400 invalid_grant",
    ])
    rc = "Access tokens were expiring and the silent refresh flow was failing because the stored refresh token was being invalidated (rotation/expiry mismatch with the IdP)."
    steps = [
        "Confirm the IdP access-token and refresh-token lifetimes and whether refresh-token rotation is enabled.",
        "Verify the application's refresh logic is sending the latest rotated refresh_token, not a cached one.",
        "Re-sync the OAuth client configuration (client_id/secret and allowed grant types) with the IdP.",
        "Clear stale tokens from the session store and have affected users sign in once cleanly.",
        "Monitor for invalid_grant errors over the next hour to confirm the refresh flow is healthy.",
    ]
    return desc, log, rc, steps


def cluster_saml_clock_skew():
    clinic = _clinic()
    desc = pick([
        f"SSO login to PointClickCare fails for {clinic} with a SAML error. Users get bounced back to the login page "
        f"after authenticating at their identity provider. Worked fine last week.",
        f"After the customer updated their ADFS server, no one can log in via SSO. The browser shows a SAML response "
        f"error and we never reach the dashboard.",
        f"SAML assertion is being rejected. The customer's IT says nothing changed on their side but logins started "
        f"failing this afternoon for everyone using single sign-on.",
    ])
    log = pick([
        f"{_ts()} ERROR saml.consumer - SAML assertion rejected: NotOnOrAfter condition not met (assertion expired)\n"
        f"{_ts()} WARN  saml.consumer - IdP timestamp skew detected: 312s ahead of SP clock",
        f"{_ts()} ERROR Saml2 - InvalidResponse: assertion conditions failed, current time outside NotBefore/NotOnOrAfter window\n"
        f"{_ts()} DEBUG Saml2 - SP time {_ts()} vs assertion NotOnOrAfter",
    ])
    rc = "The SAML assertion was rejected due to clock skew between the customer's identity provider and the service provider, pushing the assertion outside its valid time window."
    steps = [
        "Compare the system clocks on the IdP (ADFS) and the SP; check NTP synchronization on both.",
        "Confirm the assertion's NotBefore / NotOnOrAfter window against the SP's current time in the logs.",
        "Have the customer correct NTP / time sync on the IdP host.",
        "Optionally widen the allowed clock-skew tolerance on the SP as a temporary mitigation.",
        "Retest SSO login end-to-end and confirm the assertion is accepted.",
    ]
    return desc, log, rc, steps


def cluster_mfa_push():
    clinic = _clinic()
    desc = pick([
        f"Staff at {clinic} are not receiving the MFA push notification on their phones, so they can't complete login. "
        f"Some users get it after a long delay, most get nothing at all.",
        f"MFA prompts are timing out. Users enter their password, wait for the push, and it never arrives. "
        f"They are stuck at the verification screen.",
        f"Multi-factor authentication is failing - the second-factor push doesn't show up. A few staff can use the "
        f"backup code but most are locked out at the MFA step.",
    ])
    log = pick([
        f"{_ts()} WARN  mfa.push - push delivery to device returned status=pending, no ACK after 60s\n"
        f"{_ts()} ERROR mfa.flow - second factor timeout, denying authentication",
        f"{_ts()} ERROR MfaService - challenge expired before verification; push provider latency high\n"
        f"{_ts()} INFO  MfaService - falling back to denied state",
    ])
    rc = "MFA push challenges were timing out before delivery due to latency/connectivity between the MFA provider and end-user devices, so the second factor was never confirmed."
    steps = [
        "Check the MFA provider status page and the connection between the app and the MFA service.",
        "Verify push notification delivery is not blocked by the customer's mobile device management or firewall.",
        "Increase the MFA challenge timeout slightly if provider latency is high.",
        "Provide affected users with backup codes as an interim workaround.",
        "Confirm push delivery resumes and remove the temporary timeout change once stable.",
    ]
    return desc, log, rc, steps


def cluster_oidc_redirect():
    desc = pick([
        "New SSO setup for a customer fails right after they authenticate - the browser shows a redirect_uri mismatch "
        "error and never returns to the app. This is a fresh OpenID Connect integration.",
        "We're onboarding a customer to OpenID login and getting an 'invalid redirect URI' error. Auth at the IdP "
        "succeeds but the callback is rejected.",
        "OIDC login is broken for one customer only. After the identity provider login, we get an error about the "
        "callback URL not being registered.",
    ])
    log = (
        f"{_ts()} ERROR oidc.callback - redirect_uri mismatch: received https://app.example.com/cb "
        f"not in registered list\n"
        f"{_ts()} WARN  oidc.client - rejecting authorization code exchange"
    )
    rc = "The OpenID Connect callback failed because the redirect_uri sent by the app was not in the list of registered redirect URIs at the identity provider."
    steps = [
        "Capture the exact redirect_uri the app is sending from the error log.",
        "Compare it character-for-character against the redirect URIs registered at the IdP (watch trailing slashes and http vs https).",
        "Register the correct redirect_uri at the IdP or correct the value in the app config.",
        "Re-run the authorization code flow for the affected customer.",
        "Confirm the callback succeeds and the user reaches the dashboard.",
    ]
    return desc, log, rc, steps


def cluster_hl7_msh():
    partner = _partner()
    desc = pick([
        f"Inbound HL7 messages from {partner} are failing to process. The interface engine logs a parse error on the "
        f"MSH segment and the messages land in the error queue instead of creating records.",
        f"ADT feed from the hospital stopped posting to resident charts. The integration log shows the HL7 message "
        f"can't be parsed - something about the MSH header being malformed.",
        f"We're getting HL7 parse failures since {partner} changed their interface. Messages are rejected at the very "
        f"first segment and nothing downstream gets created.",
    ])
    log = pick([
        f"{_ts()} ERROR hl7.parser - MSH segment malformed: expected field separator '|' at position 4, got '^'\n"
        f"{_ts()} ERROR hl7.router - message MSG00417 moved to error queue",
        f"{_ts()} ERROR HL7Engine - unable to parse MSH; encoding characters field does not match declared separators\n"
        f"{_ts()} WARN  HL7Engine - rejecting ADT^A01 message, ACK AE returned to sender",
    ])
    rc = "The HL7 message was rejected because the MSH segment declared encoding characters/field separators that did not match the actual delimiters used in the message body."
    steps = [
        "Pull the raw rejected HL7 message from the error queue and inspect the MSH-1 and MSH-2 fields.",
        "Confirm the declared field separator and encoding characters match what the message body actually uses.",
        "Coordinate with the partner to correct the message format, or add a transform to normalize delimiters on inbound.",
        "Reprocess the messages sitting in the error queue once the format is corrected.",
        "Verify downstream records are created and send a clean ACK back to the sender.",
    ]
    return desc, log, rc, steps


def cluster_hl7_missing_field():
    partner = _partner()
    desc = pick([
        f"HL7 results from {partner} are being accepted but allergy information isn't showing up on resident charts. "
        f"The integration log mentions a missing required field in the AL1 segment.",
        f"Lab interface is dropping certain messages - the log says a required PID field is empty so the message can't "
        f"be matched to a resident.",
        f"Some inbound HL7 messages fail validation because a required field is missing. It seems to be only messages "
        f"from one sending facility.",
    ])
    log = pick([
        f"{_ts()} ERROR hl7.validate - required field AL1-3 (allergen code) is empty; failing validation\n"
        f"{_ts()} WARN  hl7.router - message held, not posted to chart",
        f"{_ts()} ERROR HL7Engine - PID-3 (patient identifier list) missing; cannot match resident\n"
        f"{_ts()} INFO  HL7Engine - message parked for manual review",
    ])
    rc = "Messages from one sending facility omitted a required field (e.g. AL1-3 allergen code or PID-3 patient identifier), so the message passed parsing but failed content validation and was not posted."
    steps = [
        "Identify the specific required field flagged in the validation error.",
        "Confirm with the sending facility whether that field is expected to be populated in their feed.",
        "Either request the sender include the field, or relax/transform the validation rule if the field is genuinely optional for this feed.",
        "Reprocess parked messages after the rule or feed is corrected.",
        "Confirm the data now posts to the correct resident record.",
    ]
    return desc, log, rc, steps


def cluster_hl7_mllp():
    partner = _partner()
    desc = pick([
        f"The HL7 connection to {partner} keeps dropping. Messages queue up and then a batch fails when the link goes "
        f"down. The interface reconnects but we lose throughput.",
        f"Our MLLP listener for the lab feed disconnects every few minutes. We see connection reset errors and messages "
        f"piling up in the outbound queue.",
        f"Integration with the hospital ADT feed is unstable - the TCP/MLLP connection resets repeatedly and messages "
        f"time out waiting for an ACK.",
    ])
    log = (
        f"{_ts()} ERROR mllp.listener - connection reset by peer (ECONNRESET)\n"
        f"{_ts()} WARN  mllp.listener - no ACK received within 30s, retrying\n"
        f"{_ts()} INFO  mllp.listener - reconnecting to {random.randint(10,250)}.0.0.{random.randint(2,254)}:2575"
    )
    rc = "The MLLP/TCP connection to the partner was being reset repeatedly (idle timeout or network device closing the socket), causing missed ACKs and queued messages."
    steps = [
        "Check for a firewall or load balancer idle-timeout closing the MLLP socket between messages.",
        "Enable TCP keep-alive / MLLP heartbeat so the connection isn't seen as idle.",
        "Confirm both ends agree on the MLLP framing and ACK timeout values.",
        "Coordinate with the partner's network team on any device resetting long-lived connections.",
        "Monitor the connection for sustained stability and confirm queued messages drain.",
    ]
    return desc, log, rc, steps


def cluster_sql_pool():
    desc = pick([
        "The application gets very slow and then throws errors during the morning rush. It looks like the database "
        "connections run out - users see timeouts opening resident charts around 8am.",
        "We're seeing intermittent 'timeout expired' errors from the database under load. It recovers on its own after "
        "a few minutes but recurs at peak times.",
        "Reports and chart loads start failing with connection timeouts when many users are on at once. The SQL Server "
        "itself looks healthy, but the app can't get a connection.",
    ])
    log = pick([
        f"{_ts()} ERROR data.pool - Timeout expired. The timeout period elapsed prior to obtaining a connection from the pool\n"
        f"{_ts()} WARN  data.pool - active=100 idle=0 max=100; pool exhausted",
        f"{_ts()} ERROR SqlClient - connection pool limit reached (max 100), request queued then timed out after 30s\n"
        f"{_ts()} WARN  SqlClient - long-running query holding connection for 48s",
    ])
    rc = "The connection pool was exhausted under peak load because connections were not being released promptly (pool size too small and/or long-running queries holding connections)."
    steps = [
        "Confirm from the logs that the pool is hitting its max size and requests are queuing.",
        "Identify long-running or non-disposed queries that hold connections open.",
        "Fix connection leaks (ensure connections are closed/disposed) and tune slow queries.",
        "Increase the max pool size as an interim measure if the database can support it.",
        "Re-test under peak-like load and confirm timeouts stop.",
    ]
    return desc, log, rc, steps


def cluster_sql_deadlock():
    desc = pick([
        "Certain save operations randomly fail with a database error and the user has to retry. It seems to happen when "
        "two people edit related records at the same time.",
        "We get intermittent 'transaction was deadlocked' errors when staff update care plans simultaneously. Retrying "
        "usually works but it's confusing for users.",
        "Saving an assessment occasionally fails with a deadlock error during busy periods. No data loss but the "
        "operation has to be repeated.",
    ])
    log = (
        f"{_ts()} ERROR sql.tx - Transaction (Process ID 57) was deadlocked on lock resources with another process "
        f"and has been chosen as the deadlock victim\n"
        f"{_ts()} WARN  sql.tx - rolling back transaction, advising retry"
    )
    rc = "Concurrent transactions updating related rows acquired locks in conflicting order, producing a SQL Server deadlock in which one transaction was chosen as the victim and rolled back."
    steps = [
        "Capture the deadlock graph from SQL Server to identify the conflicting statements and lock order.",
        "Ensure transactions acquire locks in a consistent order and keep transactions short.",
        "Add appropriate indexes to reduce lock footprint on the hot tables.",
        "Implement a brief automatic retry on deadlock-victim errors in the app.",
        "Monitor deadlock frequency after the changes.",
    ]
    return desc, log, rc, steps


def cluster_sql_login():
    clinic = _clinic()
    desc = pick([
        f"After a server maintenance window, the {clinic} environment can't connect to its database at all. The app "
        f"shows a login failed error for the service account.",
        "The application won't start - it reports that the SQL login failed for the service account. This began right "
        "after a password rotation.",
        "Database connection is refused with a login error. The DB is up and other apps can reach it, but our service "
        "account is being rejected.",
    ])
    log = (
        f"{_ts()} ERROR data.conn - Login failed for user 'svc_pcc' (Error 18456, State 8: password mismatch)\n"
        f"{_ts()} FATAL app.startup - cannot establish database connection, aborting"
    )
    rc = "The application's SQL Server service account credentials were out of date (password rotated or account locked), so authentication to the database failed."
    steps = [
        "Confirm the SQL error state (18456 State 8 indicates a password mismatch) to distinguish from a missing login.",
        "Verify the service account password in the app's connection string / secret store matches the current SQL login.",
        "Reset/realign the service account password and confirm the account is not locked or disabled.",
        "Restart the application and confirm it connects.",
        "Document the credential in the secret manager so the next rotation updates both sides.",
    ]
    return desc, log, rc, steps


def cluster_api_429():
    partner = _partner()
    desc = pick([
        f"Our integration with {partner} is failing during nightly sync. A lot of requests come back with a 429 error "
        f"and the sync finishes incomplete.",
        f"The {partner} API is returning 'too many requests' for our batch job. We back off but the job still doesn't "
        f"complete all records.",
        f"Partner API calls to {partner} are getting rate limited. Most calls during the bulk export fail with HTTP 429 "
        f"and we end up missing data.",
    ])
    log = (
        f"{_ts()} WARN  api.client - {partner} responded HTTP 429 Too Many Requests (Retry-After: 30)\n"
        f"{_ts()} ERROR sync.batch - 142 of 800 records failed after exhausting retries"
    )
    rc = "The partner API was rate-limiting our batch job (HTTP 429) because requests were sent faster than the partner's allowed rate and the client wasn't honoring Retry-After/backoff correctly."
    steps = [
        "Confirm the partner's documented rate limit and whether Retry-After is being respected by the client.",
        "Add exponential backoff with jitter and honor the Retry-After header on 429 responses.",
        "Throttle the batch job's concurrency to stay under the partner's limit.",
        "Re-run the failed records once throttling is in place.",
        "Monitor the next nightly sync for completeness.",
    ]
    return desc, log, rc, steps


def cluster_api_500():
    partner = _partner()
    desc = pick([
        f"Calls to {partner} started returning server errors this afternoon. Our requests look unchanged but we get a "
        f"500 back and the data doesn't sync.",
        f"The {partner} integration is throwing 500 Internal Server Error on roughly half of requests. Retrying "
        f"sometimes works, suggesting it's on their side.",
        f"We're getting intermittent 500 responses from a partner endpoint. The payloads are valid and the same request "
        f"succeeds minutes later.",
    ])
    log = (
        f"{_ts()} ERROR api.client - {partner} returned HTTP 500 Internal Server Error for POST /v2/results\n"
        f"{_ts()} INFO  api.client - request payload validated locally OK, error appears upstream"
    )
    rc = "The failures were upstream server errors (HTTP 500) on the partner's endpoint; our request payloads were valid, so the fault was on the partner side rather than in our integration."
    steps = [
        "Confirm our outbound payloads validate against the partner's schema (rule out a malformed request).",
        "Correlate the 500s with a timestamp/request-id to share with the partner's support team.",
        "Open a ticket with the partner including the failing request-ids and response bodies.",
        "Add retries with backoff so transient upstream 500s self-heal where safe to retry.",
        "Confirm sync completeness once the partner resolves the upstream issue.",
    ]
    return desc, log, rc, steps


def cluster_api_webhook_sig():
    partner = _partner()
    desc = pick([
        f"Webhooks from {partner} are being rejected by our endpoint. They say they're sending them, but our system "
        f"logs a signature verification failure and ignores the events.",
        f"We stopped receiving event updates from {partner}. Investigation shows the incoming webhooks fail our HMAC "
        f"signature check, so they're discarded.",
        f"Inbound webhook events are failing authentication. The signature header doesn't match what we compute, so the "
        f"payloads are dropped.",
    ])
    log = (
        f"{_ts()} WARN  webhook.verify - HMAC signature mismatch: computed != header X-Signature\n"
        f"{_ts()} ERROR webhook.handler - rejecting event evt_{random.randint(10000,99999)} as unauthenticated"
    )
    rc = "Inbound webhook events failed HMAC signature verification because the shared signing secret was out of sync (rotated on the partner side) or the signature was computed over a different payload encoding."
    steps = [
        "Confirm the signing secret configured locally matches the partner's current secret.",
        "Verify the signature is computed over the exact raw request body (no re-serialization) and the same algorithm.",
        "Re-sync the shared secret if the partner rotated it.",
        "Have the partner replay a recent event to confirm verification now passes.",
        "Confirm events resume flowing into the system.",
    ]
    return desc, log, rc, steps


def cluster_tls_expired():
    partner = _partner()
    desc = pick([
        f"Our connection to {partner} broke this morning with a certificate error. Nothing changed on our end - it just "
        f"started failing the TLS handshake.",
        f"Integration calls are failing with an SSL certificate error. It looks like the remote certificate is no "
        f"longer valid.",
        f"All HTTPS calls to one partner endpoint fail with a certificate expired message. Other partners are fine.",
    ])
    log = (
        f"{_ts()} ERROR tls.handshake - certificate verify failed: certificate has expired\n"
        f"{_ts()} ERROR api.client - SSL handshake aborted with {partner} endpoint"
    )
    rc = "The TLS handshake failed because the partner's server certificate had expired, so our client correctly refused to establish the connection."
    steps = [
        "Inspect the remote certificate's validity dates to confirm expiry.",
        "Notify the partner that their server certificate has expired and needs renewal.",
        "Do NOT disable certificate validation as a workaround - it defeats the security control.",
        "Once the partner renews, confirm the new certificate chain is trusted.",
        "Retest the handshake and confirm calls succeed.",
    ]
    return desc, log, rc, steps


def cluster_tls_protocol():
    partner = _partner()
    desc = pick([
        f"After a security hardening change, we can no longer connect to {partner}. The handshake fails - it looks like "
        f"a protocol version problem.",
        "An older partner system can't connect to us anymore. We disabled old TLS versions for compliance and now their "
        "handshake is rejected.",
        f"TLS negotiation fails with {partner}. We require TLS 1.2+ now and their endpoint seems to only offer older "
        f"protocols.",
    ])
    log = (
        f"{_ts()} ERROR tls.handshake - no protocol version overlap: peer offered TLSv1.0, we require TLSv1.2+\n"
        f"{_ts()} ERROR tls.handshake - handshake_failure (40)"
    )
    rc = "The TLS handshake failed because the two ends had no overlapping supported protocol version - one side required TLS 1.2+ while the other only offered TLS 1.0/1.1."
    steps = [
        "Identify which side requires the newer protocol and which only offers the older one from the handshake log.",
        "Work with the partner to enable TLS 1.2+ on their endpoint (the correct long-term fix).",
        "Avoid re-enabling deprecated TLS versions for compliance reasons unless absolutely unavoidable and time-boxed.",
        "Confirm a protocol version is shared between both ends.",
        "Retest and confirm the handshake completes.",
    ]
    return desc, log, rc, steps


def cluster_tls_cipher():
    partner = _partner()
    desc = pick([
        f"Handshake with {partner} fails even though both sides claim to support TLS 1.2. The error mentions cipher "
        f"suites not matching.",
        "A partner connection fails at the TLS layer with a cipher-related error after we tightened our allowed cipher "
        "list.",
        f"We can't complete the secure handshake with {partner} - it looks like there's no common cipher suite between "
        f"us.",
    ])
    log = (
        f"{_ts()} ERROR tls.handshake - no shared cipher suites; client offered ECDHE-RSA-AES256, server requires "
        f"different set\n"
        f"{_ts()} ERROR tls.handshake - handshake_failure (40)"
    )
    rc = "The TLS handshake failed because there was no cipher suite common to both ends after the allowed cipher list was tightened on one side."
    steps = [
        "Compare the cipher suites offered by the client against those accepted by the server.",
        "Identify at least one strong, modern cipher both ends support and ensure it is enabled.",
        "Coordinate the cipher policy with the partner so a secure overlap exists.",
        "Avoid enabling weak ciphers purely to force a match.",
        "Retest and confirm a shared cipher is negotiated.",
    ]
    return desc, log, rc, steps


def cluster_bug_null():
    clinic = _clinic()
    desc = pick([
        f"Some users at {clinic} get a blank screen / error when they open a specific resident's profile. Other "
        f"residents open fine. It's reproducible for that one record.",
        "A certain page throws an error and won't load for a subset of residents. The page is blank with a generic "
        "error message.",
        "Opening the care plan for some residents crashes the page. It seems tied to records that are missing some "
        "optional data.",
    ])
    log = (
        f"{_ts()} ERROR web.render - NullReferenceException at CarePlanView.Render(), object reference not set\n"
        f"{_ts()} ERROR web.render - failed to render page for residentId={random.randint(1000,9999)}"
    )
    rc = "A null-reference error occurred when rendering the page for records that were missing an optional field the code assumed was always present."
    steps = [
        "Reproduce with one of the affected resident records and capture the stack trace.",
        "Identify the field the rendering code dereferences without a null check.",
        "Add a null/empty guard so the page renders gracefully when the optional field is absent.",
        "Backfill or correct the data where appropriate.",
        "Deploy the fix and confirm the affected records now load.",
    ]
    return desc, log, rc, steps


def cluster_bug_report_timeout():
    desc = pick([
        "A large facility report times out and never finishes for customers with a lot of residents. Smaller customers "
        "can run the same report fine.",
        "The end-of-month report spins and then errors out for big customers. It looks like it's pulling too much data "
        "at once.",
        "Generating the census report fails for large sites - it just times out. Same report works for small sites.",
    ])
    log = (
        f"{_ts()} ERROR report.engine - request exceeded 120s execution timeout while building census report\n"
        f"{_ts()} WARN  report.engine - result set ~{random.randint(50,250)}k rows loaded into memory"
    )
    rc = "The report timed out for large customers because it loaded the entire result set at once instead of paginating/streaming, exceeding the execution timeout under high row counts."
    steps = [
        "Confirm the timeout correlates with high row counts for large customers.",
        "Add pagination or streaming so the report processes data in chunks instead of all at once.",
        "Push aggregation down to the database where possible to reduce rows returned.",
        "Add appropriate indexes to support the report's queries.",
        "Re-test on a large dataset and confirm the report completes within the timeout.",
    ]
    return desc, log, rc, steps


# Registry: (category, count, build_fn). Counts sum to 150.
CLUSTERS = [
    # SSO/Auth (38)
    ("SSO/Auth", 11, cluster_oauth_expiry),
    ("SSO/Auth", 9, cluster_saml_clock_skew),
    ("SSO/Auth", 9, cluster_mfa_push),
    ("SSO/Auth", 9, cluster_oidc_redirect),
    # HL7 Integration (27)
    ("HL7 Integration", 10, cluster_hl7_msh),
    ("HL7 Integration", 9, cluster_hl7_missing_field),
    ("HL7 Integration", 8, cluster_hl7_mllp),
    # SQL/Database (25)
    ("SQL/Database", 9, cluster_sql_pool),
    ("SQL/Database", 8, cluster_sql_deadlock),
    ("SQL/Database", 8, cluster_sql_login),
    # API/Partner Integration (27)
    ("API/Partner Integration", 9, cluster_api_429),
    ("API/Partner Integration", 9, cluster_api_500),
    ("API/Partner Integration", 9, cluster_api_webhook_sig),
    # TLS/SSL (18)
    ("TLS/SSL", 6, cluster_tls_expired),
    ("TLS/SSL", 6, cluster_tls_protocol),
    ("TLS/SSL", 6, cluster_tls_cipher),
    # General Bug (15)
    ("General Bug", 8, cluster_bug_null),
    ("General Bug", 7, cluster_bug_report_timeout),
]


def generate_tickets():
    tickets = []
    counter = 1
    for category, count, build_fn in CLUSTERS:
        for _ in range(count):
            desc, log, rc, steps = build_fn()
            tickets.append({
                "ticket_id": f"TKT-{counter:04d}",
                "problem_description": desc,
                "log_snippet": log,
                "root_cause": rc,
                "resolution_steps": steps,
                "category": category,
                "resolved_date": random_date(),
            })
            counter += 1
    # Shuffle so categories aren't in blocks (more realistic export ordering).
    random.shuffle(tickets)
    return tickets


def main():
    tickets = generate_tickets()
    os.makedirs("data", exist_ok=True)
    out_path = os.path.join("data", "tickets.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(tickets, f, indent=2, ensure_ascii=False)

    print(f"Generated {len(tickets)} tickets -> {out_path}")
    # Category breakdown for a quick sanity check.
    counts = {}
    for t in tickets:
        counts[t["category"]] = counts.get(t["category"], 0) + 1
    print("Category breakdown:")
    for cat, n in sorted(counts.items()):
        print(f"  {cat:28s} {n}")


if __name__ == "__main__":
    main()
