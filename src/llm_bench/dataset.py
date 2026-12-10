"""Reproducible zero-network golden dataset of 25 messy incident reports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from llm_bench.schemas import (
    ImpactMetrics,
    IncidentRecord,
    IncidentStatus,
    OwnershipInfo,
    RootCauseCategory,
    Severity,
)


@dataclass(frozen=True)
class DatasetExample:
    """Single benchmark input snippet paired with exact expected structured JSON."""

    example_id: str
    source_format: str
    raw_text: str
    expected: IncidentRecord


BENCHMARK_DATASET: tuple[DatasetExample, ...] = (
    DatasetExample(
        example_id="inc-01",
        source_format="slack_thread",
        raw_text=(
            "[14:02 UTC] #inc-4012-checkout\n"
            "@maya.chen: paging payments-core now. SEV1 declared for INC-4012 in us-east-1.\n"
            "checkout-api and payments-worker are throwing 502s after deploy v2.41.0 (PR-1842).\n"
            "[14:20 UTC] @maya.chen (IC): customers cannot complete checkout, 18.4% error rate.\n"
            "[14:47 UTC] @devon: rollback done, traffic healthy. Duration 45m. Status: resolved.\n"
            "Follow-up tracked in JIRA-9021."
        ),
        expected=IncidentRecord(
            incident_id="INC-4012",
            severity=Severity.SEV1,
            status=IncidentStatus.RESOLVED,
            region="us-east-1",
            root_cause_category=RootCauseCategory.DEPLOYMENT,
            impact=ImpactMetrics(
                affected_services=["checkout-api", "payments-worker"],
                customer_impact=True,
                duration_minutes=45,
                error_rate_pct=18.4,
            ),
            ownership=OwnershipInfo(
                incident_commander="maya.chen",
                escalation_team="payments-core",
            ),
            ticket_refs=["PR-1842", "JIRA-9021"],
        ),
    ),
    DatasetExample(
        example_id="inc-02",
        source_format="pagerduty_alert",
        raw_text=(
            "PAGERDUTY HIGH-URGENCY ALERT | INC-4019 | SEV2\n"
            "Region: eu-west-1 | Team paged: search-platform\n"
            "Services impacted: catalog-search, query-router\n"
            "Symptom: p99 latency > 8s and 6.2% 503 responses visible to storefront shoppers.\n"
            "IC assigned: Omar Hassan. Investigating; root cause unknown, still ongoing.\n"
            "No Jira ticket filed yet."
        ),
        expected=IncidentRecord(
            incident_id="INC-4019",
            severity=Severity.SEV2,
            status=IncidentStatus.INVESTIGATING,
            region="eu-west-1",
            root_cause_category=None,
            impact=ImpactMetrics(
                affected_services=["catalog-search", "query-router"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=6.2,
            ),
            ownership=OwnershipInfo(
                incident_commander="Omar Hassan",
                escalation_team="search-platform",
            ),
            ticket_refs=[],
        ),
    ),
    DatasetExample(
        example_id="inc-03",
        source_format="handoff_email",
        raw_text=(
            "Subject: Shift handoff - INC-4025 (SEV3) internal ETL lag\n"
            "Hi all, quick update before I sign off.\n"
            "metrics-ingestor fell behind by 2 hours in us-west-2 because a bad feature flag\n"
            "config push reduced worker concurrency (see CFG-311). Internal dashboards only,\n"
            "zero customer impact. Error rate was not measured. Status is mitigated as of 09:30\n"
            "after reverting the flag; incident lasted 1h 30m. Escalation team: data-pipeline.\n"
            "No formal IC was assigned."
        ),
        expected=IncidentRecord(
            incident_id="INC-4025",
            severity=Severity.SEV3,
            status=IncidentStatus.MITIGATED,
            region="us-west-2",
            root_cause_category=RootCauseCategory.CONFIG_CHANGE,
            impact=ImpactMetrics(
                affected_services=["metrics-ingestor"],
                customer_impact=False,
                duration_minutes=90,
                error_rate_pct=None,
            ),
            ownership=OwnershipInfo(
                incident_commander=None,
                escalation_team="data-pipeline",
            ),
            ticket_refs=["CFG-311"],
        ),
    ),
    DatasetExample(
        example_id="inc-04",
        source_format="statuspage_note",
        raw_text=(
            "INTERNAL DRAFT // INC-4033 // Severity: sev1 // Scope: global\n"
            "Upstream DNS provider outage caused 42.0% request failures across auth-gateway,\n"
            "session-service, and web-edge. Customers unable to log in.\n"
            "Root cause identified as third-party dependency outage; status remains identified\n"
            "while failover propagates. Incident Commander: Elena Rostova (core-edge).\n"
            "Refs: ENG-7710, ENG-7712. Ongoing, no final duration."
        ),
        expected=IncidentRecord(
            incident_id="INC-4033",
            severity=Severity.SEV1,
            status=IncidentStatus.IDENTIFIED,
            region="global",
            root_cause_category=RootCauseCategory.DEPENDENCY_OUTAGE,
            impact=ImpactMetrics(
                affected_services=["auth-gateway", "session-service", "web-edge"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=42.0,
            ),
            ownership=OwnershipInfo(
                incident_commander="Elena Rostova",
                escalation_team="core-edge",
            ),
            ticket_refs=["ENG-7710", "ENG-7712"],
        ),
    ),
    DatasetExample(
        example_id="inc-05",
        source_format="postmortem_fragment",
        raw_text=(
            "Postmortem stub: INC-4041\n"
            "- Severity: SEV2 | Final state: resolved | Duration: 2h 15m\n"
            "- Region: ap-southeast-1\n"
            "- Affected: orders-db-proxy, inventory-api\n"
            "- Trigger: primary Postgres connection pool saturation during flash sale (database).\n"
            "- Customer impact: yes, 9.5% of order placements returned 500.\n"
            "- IC: Kenji Sato | Team: storage-sre | Tickets: DB-518, PR-2204"
        ),
        expected=IncidentRecord(
            incident_id="INC-4041",
            severity=Severity.SEV2,
            status=IncidentStatus.RESOLVED,
            region="ap-southeast-1",
            root_cause_category=RootCauseCategory.DATABASE,
            impact=ImpactMetrics(
                affected_services=["orders-db-proxy", "inventory-api"],
                customer_impact=True,
                duration_minutes=135,
                error_rate_pct=9.5,
            ),
            ownership=OwnershipInfo(
                incident_commander="Kenji Sato",
                escalation_team="storage-sre",
            ),
            ticket_refs=["DB-518", "PR-2204"],
        ),
    ),
    DatasetExample(
        example_id="inc-06",
        source_format="slack_thread",
        raw_text=(
            "[03:11] @tomas: minor noise alert INC-4048 (sev4) on staging-sync-cron.\n"
            "[03:19] @tomas: disk filled up on worker nodes (capacity exhaustion) in us-east-2.\n"
            "Cleared old snapshots, job back to green after 22 mins. Zero customer impact,\n"
            "no error rate tracked. Resolved. Owned by infra-ops, no IC needed. Ref OPS-119."
        ),
        expected=IncidentRecord(
            incident_id="INC-4048",
            severity=Severity.SEV4,
            status=IncidentStatus.RESOLVED,
            region="us-east-2",
            root_cause_category=RootCauseCategory.CAPACITY_EXHAUSTION,
            impact=ImpactMetrics(
                affected_services=["staging-sync-cron"],
                customer_impact=False,
                duration_minutes=22,
                error_rate_pct=None,
            ),
            ownership=OwnershipInfo(
                incident_commander=None,
                escalation_team="infra-ops",
            ),
            ticket_refs=["OPS-119"],
        ),
    ),
    DatasetExample(
        example_id="inc-07",
        source_format="pagerduty_alert",
        raw_text=(
            "SEC-OPS ESCALATION | INC-4052 | SEV1 | Status: mitigated\n"
            "Credential stuffing burst tripped WAF rules and degraded login-api.\n"
            "Root cause category: security. External users experienced 31.8% failed logins\n"
            "for 38 minutes before rate-limit rules stabilized traffic.\n"
            "IC: Nadia Al-Mansoor. Escalation team: sec-response.\n"
            "Region not specified in alert. Linked: SEC-804, JIRA-9102."
        ),
        expected=IncidentRecord(
            incident_id="INC-4052",
            severity=Severity.SEV1,
            status=IncidentStatus.MITIGATED,
            region=None,
            root_cause_category=RootCauseCategory.SECURITY,
            impact=ImpactMetrics(
                affected_services=["login-api"],
                customer_impact=True,
                duration_minutes=38,
                error_rate_pct=31.8,
            ),
            ownership=OwnershipInfo(
                incident_commander="Nadia Al-Mansoor",
                escalation_team="sec-response",
            ),
            ticket_refs=["SEC-804", "JIRA-9102"],
        ),
    ),
    DatasetExample(
        example_id="inc-08",
        source_format="terse_notes",
        raw_text=(
            "INC-4060 | sev2 | eu-central-1 | network BGP flap between transit POPs.\n"
            "Services: media-cdn-origin, video-transcoder.\n"
            "Packet loss caused 4.7% playback errors for EU viewers. Still mitigated (monitoring\n"
            "carrier routes), lasted 65m so far -> wait, duration recorded as 65 min.\n"
            "IC: Lucas Weber | Escalated to: neteng | Tickets: NET-302"
        ),
        expected=IncidentRecord(
            incident_id="INC-4060",
            severity=Severity.SEV2,
            status=IncidentStatus.MITIGATED,
            region="eu-central-1",
            root_cause_category=RootCauseCategory.NETWORK,
            impact=ImpactMetrics(
                affected_services=["media-cdn-origin", "video-transcoder"],
                customer_impact=True,
                duration_minutes=65,
                error_rate_pct=4.7,
            ),
            ownership=OwnershipInfo(
                incident_commander="Lucas Weber",
                escalation_team="neteng",
            ),
            ticket_refs=["NET-302"],
        ),
    ),
    DatasetExample(
        example_id="inc-09",
        source_format="handoff_email",
        raw_text=(
            "From: oncall@example.internal\n"
            "Re: INC-4067 billing-pdf-worker stalls\n"
            "Team, we opened INC-4067 as SEV3. Right now status is investigating.\n"
            "Only billing-pdf-worker is impacted; invoice emails are delayed for end customers\n"
            "(customer impact = true), though HTTP error rate is not applicable/not reported.\n"
            "Region: us-east-1. Root cause has not been determined yet.\n"
            "Priya Nair is acting as IC; billing-eng is paged. Refs: BILL-442."
        ),
        expected=IncidentRecord(
            incident_id="INC-4067",
            severity=Severity.SEV3,
            status=IncidentStatus.INVESTIGATING,
            region="us-east-1",
            root_cause_category=None,
            impact=ImpactMetrics(
                affected_services=["billing-pdf-worker"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=None,
            ),
            ownership=OwnershipInfo(
                incident_commander="Priya Nair",
                escalation_team="billing-eng",
            ),
            ticket_refs=["BILL-442"],
        ),
    ),
    DatasetExample(
        example_id="inc-10",
        source_format="slack_thread",
        raw_text=(
            "#ops-alerts\n"
            "bot: INC-4074 triggered SEV2 in us-west-1 for notification-dispatcher.\n"
            "@sam.kim: third-party SMS gateway API went down (dependency_outage), 100% of SMS\n"
            "OTP sends failing! Customers blocked from 2FA.\n"
            "@sam.kim: marking status=identified, taking IC. Team: messaging-core.\n"
            "No ticket refs yet, outage ongoing."
        ),
        expected=IncidentRecord(
            incident_id="INC-4074",
            severity=Severity.SEV2,
            status=IncidentStatus.IDENTIFIED,
            region="us-west-1",
            root_cause_category=RootCauseCategory.DEPENDENCY_OUTAGE,
            impact=ImpactMetrics(
                affected_services=["notification-dispatcher"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=100.0,
            ),
            ownership=OwnershipInfo(
                incident_commander="sam.kim",
                escalation_team="messaging-core",
            ),
            ticket_refs=[],
        ),
    ),
    DatasetExample(
        example_id="inc-11",
        source_format="postmortem_fragment",
        raw_text=(
            "Incident Summary INC-4081\n"
            "Severity: sev3 | Status: resolved | Region: global\n"
            "Bad canary release on feature-flags-api caused 1.5% 500s for internal admin tools\n"
            "only (no external customer impact). Rolled back deployment PR-3011 in 14 minutes.\n"
            "IC: Hannah Brooks | Escalation team: platform-core | Also linked: ENG-8100."
        ),
        expected=IncidentRecord(
            incident_id="INC-4081",
            severity=Severity.SEV3,
            status=IncidentStatus.RESOLVED,
            region="global",
            root_cause_category=RootCauseCategory.DEPLOYMENT,
            impact=ImpactMetrics(
                affected_services=["feature-flags-api"],
                customer_impact=False,
                duration_minutes=14,
                error_rate_pct=1.5,
            ),
            ownership=OwnershipInfo(
                incident_commander="Hannah Brooks",
                escalation_team="platform-core",
            ),
            ticket_refs=["PR-3011", "ENG-8100"],
        ),
    ),
    DatasetExample(
        example_id="inc-12",
        source_format="terse_notes",
        raw_text=(
            "INC-4088 (SEV4) - resolved\n"
            "log-archiver missed S3 lifecycle tagging due to IAM policy typo (config_change).\n"
            "No region specified, no customer impact, 0.0% user error rate.\n"
            "Lasted 180 minutes (3h). Team: observability. No IC assigned. Tickets: OBS-77, PR-412."
        ),
        expected=IncidentRecord(
            incident_id="INC-4088",
            severity=Severity.SEV4,
            status=IncidentStatus.RESOLVED,
            region=None,
            root_cause_category=RootCauseCategory.CONFIG_CHANGE,
            impact=ImpactMetrics(
                affected_services=["log-archiver"],
                customer_impact=False,
                duration_minutes=180,
                error_rate_pct=0.0,
            ),
            ownership=OwnershipInfo(
                incident_commander=None,
                escalation_team="observability",
            ),
            ticket_refs=["OBS-77", "PR-412"],
        ),
    ),
    DatasetExample(
        example_id="inc-13",
        source_format="slack_thread",
        raw_text=(
            "[19:05] #inc-4095\n"
            "@jorge.lima: opening INC-4095 as SEV1! Redis OOM in us-east-1 (capacity exhaustion).\n"
            "Impacted services: cart-service, pricing-engine, promo-evaluator.\n"
            "[19:14] @jorge.lima: customers getting empty carts, 27.3% request errors.\n"
            "[19:52] @jorge.lima: scaled shards, flushed stale keys. Mitigated after 47 minutes.\n"
            "IC: jorge.lima. Escalation team: commerce-sre. Refs: SRE-605."
        ),
        expected=IncidentRecord(
            incident_id="INC-4095",
            severity=Severity.SEV1,
            status=IncidentStatus.MITIGATED,
            region="us-east-1",
            root_cause_category=RootCauseCategory.CAPACITY_EXHAUSTION,
            impact=ImpactMetrics(
                affected_services=["cart-service", "pricing-engine", "promo-evaluator"],
                customer_impact=True,
                duration_minutes=47,
                error_rate_pct=27.3,
            ),
            ownership=OwnershipInfo(
                incident_commander="jorge.lima",
                escalation_team="commerce-sre",
            ),
            ticket_refs=["SRE-605"],
        ),
    ),
    DatasetExample(
        example_id="inc-14",
        source_format="pagerduty_alert",
        raw_text=(
            "ALERT INC-4103 | Priority: SEV2 | State: identified\n"
            "Region: ap-northeast-1\n"
            "Impacted: ledger-writer, settlement-api\n"
            "Deadlock introduced by schema migration on accounts table (database issue).\n"
            "Customer impact: yes. Error rate: 12.0%.\n"
            "IC: Mei Lin. Team: core-ledger. Ticket: FIN-992, DB-614. Still ongoing."
        ),
        expected=IncidentRecord(
            incident_id="INC-4103",
            severity=Severity.SEV2,
            status=IncidentStatus.IDENTIFIED,
            region="ap-northeast-1",
            root_cause_category=RootCauseCategory.DATABASE,
            impact=ImpactMetrics(
                affected_services=["ledger-writer", "settlement-api"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=12.0,
            ),
            ownership=OwnershipInfo(
                incident_commander="Mei Lin",
                escalation_team="core-ledger",
            ),
            ticket_refs=["FIN-992", "DB-614"],
        ),
    ),
    DatasetExample(
        example_id="inc-15",
        source_format="statuspage_note",
        raw_text=(
            "Status update for INC-4110 (sev3): resolved.\n"
            "A cross-AZ NAT gateway timeout in us-west-2 caused intermittent webhook delivery\n"
            "retries on webhook-relay (network issue). Customers saw delayed webhooks\n"
            "(customer_impact: true) with a 2.8% delivery error rate over 31 minutes.\n"
            "IC: Rachel Green. Team: integrations-eng. No tickets linked."
        ),
        expected=IncidentRecord(
            incident_id="INC-4110",
            severity=Severity.SEV3,
            status=IncidentStatus.RESOLVED,
            region="us-west-2",
            root_cause_category=RootCauseCategory.NETWORK,
            impact=ImpactMetrics(
                affected_services=["webhook-relay"],
                customer_impact=True,
                duration_minutes=31,
                error_rate_pct=2.8,
            ),
            ownership=OwnershipInfo(
                incident_commander="Rachel Green",
                escalation_team="integrations-eng",
            ),
            ticket_refs=[],
        ),
    ),
    DatasetExample(
        example_id="inc-16",
        source_format="handoff_email",
        raw_text=(
            "Subject: Overnight alert INC-4118 (SEV4, investigating)\n"
            "Morning folks. dev-sandbox-runner started throwing OOMKills around 02:00 UTC.\n"
            "Internal CI developers only - definitely no customer impact. Region: eu-west-2.\n"
            "Cause is still unclear, we are investigating. No error rate percentage available,\n"
            "duration unknown (ongoing). Nobody took IC and no team was formally paged.\n"
            "Tracking in CI-209."
        ),
        expected=IncidentRecord(
            incident_id="INC-4118",
            severity=Severity.SEV4,
            status=IncidentStatus.INVESTIGATING,
            region="eu-west-2",
            root_cause_category=None,
            impact=ImpactMetrics(
                affected_services=["dev-sandbox-runner"],
                customer_impact=False,
                duration_minutes=None,
                error_rate_pct=None,
            ),
            ownership=OwnershipInfo(
                incident_commander=None,
                escalation_team=None,
            ),
            ticket_refs=["CI-209"],
        ),
    ),
    DatasetExample(
        example_id="inc-17",
        source_format="postmortem_fragment",
        raw_text=(
            "INC-4124 | SEV1 | Resolved | Duration: 1h 05m (65 min)\n"
            "Scope: global\n"
            "Expired TLS leaf cert on api-gateway broke all HTTPS clients for a slice of PoPs\n"
            "(root cause: security / certificate lifecycle). Impacted: api-gateway, mobile-bff.\n"
            "Customer impact: true, peak error rate 55.5%.\n"
            "Incident Commander: David Park. Escalation team: edge-security.\n"
            "Tickets: SEC-915, PR-4409, JIRA-9511."
        ),
        expected=IncidentRecord(
            incident_id="INC-4124",
            severity=Severity.SEV1,
            status=IncidentStatus.RESOLVED,
            region="global",
            root_cause_category=RootCauseCategory.SECURITY,
            impact=ImpactMetrics(
                affected_services=["api-gateway", "mobile-bff"],
                customer_impact=True,
                duration_minutes=65,
                error_rate_pct=55.5,
            ),
            ownership=OwnershipInfo(
                incident_commander="David Park",
                escalation_team="edge-security",
            ),
            ticket_refs=["SEC-915", "PR-4409", "JIRA-9511"],
        ),
    ),
    DatasetExample(
        example_id="inc-18",
        source_format="slack_thread",
        raw_text=(
            "#inc-4131\n"
            "@claire.wu: SEV2 declared INC-4131. Bad rollout of v5.12 on recommendation-api\n"
            "and feed-ranker in us-east-1 (deployment).\n"
            "@claire.wu: 7.4% of home feed loads failed for end users. Reverted via PR-5102.\n"
            "@claire.wu: resolved in 19 mins. I served as IC; ml-serving handled rollback."
        ),
        expected=IncidentRecord(
            incident_id="INC-4131",
            severity=Severity.SEV2,
            status=IncidentStatus.RESOLVED,
            region="us-east-1",
            root_cause_category=RootCauseCategory.DEPLOYMENT,
            impact=ImpactMetrics(
                affected_services=["recommendation-api", "feed-ranker"],
                customer_impact=True,
                duration_minutes=19,
                error_rate_pct=7.4,
            ),
            ownership=OwnershipInfo(
                incident_commander="claire.wu",
                escalation_team="ml-serving",
            ),
            ticket_refs=["PR-5102"],
        ),
    ),
    DatasetExample(
        example_id="inc-19",
        source_format="terse_notes",
        raw_text=(
            "INC-4139 - sev3 - mitigated - region: ca-central-1\n"
            "analytics-warehouse queries timing out because read replica lag hit 25m (database).\n"
            "Internal BI reports affected only, no customer impact. Error rate 15.0%.\n"
            "Duration 52m. IC: Ben Carter. Escalation team: data-eng. Ref: DATA-338."
        ),
        expected=IncidentRecord(
            incident_id="INC-4139",
            severity=Severity.SEV3,
            status=IncidentStatus.MITIGATED,
            region="ca-central-1",
            root_cause_category=RootCauseCategory.DATABASE,
            impact=ImpactMetrics(
                affected_services=["analytics-warehouse"],
                customer_impact=False,
                duration_minutes=52,
                error_rate_pct=15.0,
            ),
            ownership=OwnershipInfo(
                incident_commander="Ben Carter",
                escalation_team="data-eng",
            ),
            ticket_refs=["DATA-338"],
        ),
    ),
    DatasetExample(
        example_id="inc-20",
        source_format="pagerduty_alert",
        raw_text=(
            "PD Incident INC-4146 | SEV2 | Status: investigating\n"
            "Impacted services: upload-service, media-store\n"
            "Customers reporting image upload failures (8.9% 5xx). Region omitted.\n"
            "No root cause identified yet. Ongoing (duration null).\n"
            "IC: Sofia Rossi | Team: media-platform | Ticket refs: none."
        ),
        expected=IncidentRecord(
            incident_id="INC-4146",
            severity=Severity.SEV2,
            status=IncidentStatus.INVESTIGATING,
            region=None,
            root_cause_category=None,
            impact=ImpactMetrics(
                affected_services=["upload-service", "media-store"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=8.9,
            ),
            ownership=OwnershipInfo(
                incident_commander="Sofia Rossi",
                escalation_team="media-platform",
            ),
            ticket_refs=[],
        ),
    ),
    DatasetExample(
        example_id="inc-21",
        source_format="handoff_email",
        raw_text=(
            "Subject: INC-4152 SEV3 resolved - Nginx header size config\n"
            "A proxy_buffer_size misconfiguration (config_change) in eu-west-1 rejected large\n"
            "JWT cookies on partner-api. External partners were impacted (customer impact = yes)\n"
            "with 3.6% 400 errors for 28 minutes. Fixed in CFG-889 and PR-6012.\n"
            "Escalation team: api-infra. No IC was appointed."
        ),
        expected=IncidentRecord(
            incident_id="INC-4152",
            severity=Severity.SEV3,
            status=IncidentStatus.RESOLVED,
            region="eu-west-1",
            root_cause_category=RootCauseCategory.CONFIG_CHANGE,
            impact=ImpactMetrics(
                affected_services=["partner-api"],
                customer_impact=True,
                duration_minutes=28,
                error_rate_pct=3.6,
            ),
            ownership=OwnershipInfo(
                incident_commander=None,
                escalation_team="api-infra",
            ),
            ticket_refs=["CFG-889", "PR-6012"],
        ),
    ),
    DatasetExample(
        example_id="inc-22",
        source_format="statuspage_note",
        raw_text=(
            "INC-4160 | Severity: SEV1 | Status: resolved | Region: us-east-1\n"
            "Cloud provider availability zone fiber cut caused severe packet drops (network).\n"
            "Impacted: realtime-chat, presence-broker, push-gateway.\n"
            "Customers disconnected across eastern US; 64.2% connection failure rate over 74m.\n"
            "IC: Liam O'Connor | Escalation team: realtime-sre | Tickets: NET-711, INC-DOC-41."
        ),
        expected=IncidentRecord(
            incident_id="INC-4160",
            severity=Severity.SEV1,
            status=IncidentStatus.RESOLVED,
            region="us-east-1",
            root_cause_category=RootCauseCategory.NETWORK,
            impact=ImpactMetrics(
                affected_services=["realtime-chat", "presence-broker", "push-gateway"],
                customer_impact=True,
                duration_minutes=74,
                error_rate_pct=64.2,
            ),
            ownership=OwnershipInfo(
                incident_commander="Liam O'Connor",
                escalation_team="realtime-sre",
            ),
            ticket_refs=["NET-711", "INC-DOC-41"],
        ),
    ),
    DatasetExample(
        example_id="inc-23",
        source_format="slack_thread",
        raw_text=(
            "[11:40] #sre-triage\n"
            "@ana.silva: logging INC-4168 (sev3) - worker autoscaler hit AWS vCPU quota\n"
            "(capacity_exhaustion) in ap-south-1 for batch-export-worker.\n"
            "[11:55] @ana.silva: status is identified while we wait on quota ticket OPS-904.\n"
            "Exports queued for customers (customer_impact true), no error rate metric.\n"
            "Team: export-eng. IC: ana.silva. Duration not final yet."
        ),
        expected=IncidentRecord(
            incident_id="INC-4168",
            severity=Severity.SEV3,
            status=IncidentStatus.IDENTIFIED,
            region="ap-south-1",
            root_cause_category=RootCauseCategory.CAPACITY_EXHAUSTION,
            impact=ImpactMetrics(
                affected_services=["batch-export-worker"],
                customer_impact=True,
                duration_minutes=None,
                error_rate_pct=None,
            ),
            ownership=OwnershipInfo(
                incident_commander="ana.silva",
                escalation_team="export-eng",
            ),
            ticket_refs=["OPS-904"],
        ),
    ),
    DatasetExample(
        example_id="inc-24",
        source_format="postmortem_fragment",
        raw_text=(
            "INC-4175 | sev4 | resolved\n"
            "Third-party GeoIP download endpoint returned 503 (dependency_outage), preventing\n"
            "geoip-updater from refreshing weekly tables. Cached DB kept serving normally, so\n"
            "no customer impact. Region: global. Error rate: 100.0% on updater cron.\n"
            "Lasted 120 minutes (2h). Team: core-geo. No IC. Ref: GEO-108."
        ),
        expected=IncidentRecord(
            incident_id="INC-4175",
            severity=Severity.SEV4,
            status=IncidentStatus.RESOLVED,
            region="global",
            root_cause_category=RootCauseCategory.DEPENDENCY_OUTAGE,
            impact=ImpactMetrics(
                affected_services=["geoip-updater"],
                customer_impact=False,
                duration_minutes=120,
                error_rate_pct=100.0,
            ),
            ownership=OwnershipInfo(
                incident_commander=None,
                escalation_team="core-geo",
            ),
            ticket_refs=["GEO-108"],
        ),
    ),
    DatasetExample(
        example_id="inc-25",
        source_format="terse_notes",
        raw_text=(
            "INC-4182 | SEV2 | mitigated | us-west-2\n"
            "Canary container build broke gRPC protobuf serialization on fraud-scorer and\n"
            "risk-gateway (deployment). Customer checkout checks fell back to manual review\n"
            "(customer_impact: true), error rate peaked at 11.2% over 36 minutes.\n"
            "IC: Noah Patel | Team: trust-safety | Tickets: PR-7721, RISK-509."
        ),
        expected=IncidentRecord(
            incident_id="INC-4182",
            severity=Severity.SEV2,
            status=IncidentStatus.MITIGATED,
            region="us-west-2",
            root_cause_category=RootCauseCategory.DEPLOYMENT,
            impact=ImpactMetrics(
                affected_services=["fraud-scorer", "risk-gateway"],
                customer_impact=True,
                duration_minutes=36,
                error_rate_pct=11.2,
            ),
            ownership=OwnershipInfo(
                incident_commander="Noah Patel",
                escalation_team="trust-safety",
            ),
            ticket_refs=["PR-7721", "RISK-509"],
        ),
    ),
)


def dataset_sha256() -> str:
    """Compute a deterministic SHA-256 hex digest over all dataset examples."""
    payload = [
        {
            "example_id": ex.example_id,
            "source_format": ex.source_format,
            "raw_text": ex.raw_text,
            "expected": ex.expected.model_dump(mode="json"),
        }
        for ex in BENCHMARK_DATASET
    ]
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
