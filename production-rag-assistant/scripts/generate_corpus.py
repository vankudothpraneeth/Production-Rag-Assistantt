"""Generate the original synthetic sample corpus + graded eval set.

All documents are fictional, written for this project (robotics/engineering
internal-tools flavour). No copyrighted text. Deterministic: re-running
reproduces identical files.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus"

# doc_id -> (title, [(heading, body), ...], [(question, answer_keyword), ...])
DOCS = {
 "robot-arm-manual": ("Atlas-6 Robot Arm Operations Manual", [
   ("Overview", "The Atlas-6 is a six-axis articulated robot arm with a 6 kilogram payload capacity and a 900 millimetre reach. It is designed for pick-and-place, machine tending, and inspection tasks in warehouse and light manufacturing cells."),
   ("Powering On", "To power on the Atlas-6, turn the base isolator switch to ON, wait for the controller status light to turn solid green, then press the teach pendant enable button. The boot sequence takes approximately 45 seconds and ends with a joint calibration check."),
   ("Joint Limits", "Each Atlas-6 joint has software limits set at 170 degrees for joints one to three and 150 degrees for joints four to six. Exceeding a joint limit triggers a protective stop and requires operator acknowledgement on the teach pendant before motion resumes."),
   ("Payload Configuration", "Before running a new end effector, enter its mass and centre of gravity in the payload configuration screen. Incorrect payload settings cause path deviation and can trigger torque limit faults during high-speed moves."),
   ("Emergency Stop", "Pressing any emergency stop button cuts drive power to all Atlas-6 joints within 100 milliseconds. To recover, twist the emergency stop button to release it, clear the cell, and press the reset button on the controller cabinet."),
   ("Speed Override", "The speed override slider scales programmed motion from 10 percent to 100 percent. During teach mode the override is capped at 25 percent so the operator can verify a new program safely at reduced speed."),
 ], [
   ("What payload capacity and reach does the Atlas-6 robot arm have?", "6 kilogram"),
   ("How long does the Atlas-6 boot sequence take?", "45 seconds"),
   ("What happens when an Atlas-6 joint limit is exceeded?", "protective stop"),
   ("Why must end effector mass be entered in payload configuration?", "path deviation"),
   ("How quickly does the emergency stop cut drive power?", "100 milliseconds"),
   ("What is the speed override cap during teach mode?", "25 percent"),
 ]),
 "battery-guide": ("Fleet Battery Charging Guide", [
   ("Battery Types", "The mobile robot fleet uses lithium iron phosphate battery packs rated at 48 volts and 40 ampere-hours. Each pack is expected to deliver roughly 2000 full charge cycles before capacity falls below 80 percent of its original rating."),
   ("Charging Procedure", "Dock the robot at a charging station so the contact pads align, then confirm the charger indicator turns amber. A full charge from 20 percent takes about 90 minutes, after which the indicator turns green and the robot returns to service automatically."),
   ("Low Battery Behaviour", "When battery charge falls below 25 percent, the fleet manager stops assigning new tasks to that robot and routes it to the nearest free charger. Below 10 percent the robot parks safely and raises a critical alert to the operations channel."),
   ("Battery Health Checks", "Run a battery health check every month using the diagnostic tool. Packs showing cell voltage imbalance greater than 80 millivolts should be removed from service and sent to the battery lab for balancing."),
   ("Storage", "For storage longer than two weeks, charge packs to between 40 and 60 percent and store them between 10 and 25 degrees Celsius. Never store a pack that is swollen, punctured, or showing signs of thermal damage."),
   ("Charging Safety", "Keep charging stations clear of flammable materials and never charge a pack that feels hot to the touch. If a pack vents gas or smells sweet, evacuate the area and call the safety officer immediately."),
 ], [
   ("What battery chemistry and voltage does the mobile robot fleet use?", "lithium iron phosphate"),
   ("How long does a full charge from 20 percent take?", "90 minutes"),
   ("At what charge level does the fleet manager stop assigning new tasks?", "25 percent"),
   ("What cell voltage imbalance means a pack should go to the battery lab?", "80 millivolts"),
   ("What charge level is recommended for storing packs longer than two weeks?", "40 and 60 percent"),
   ("What should you do if a battery pack vents gas?", "evacuate"),
 ]),
 "safety-policy": ("Warehouse Robot Safety Policy", [
   ("Purpose", "This policy defines how people and robots share warehouse space safely. It applies to all employees, contractors, and visitors entering robot operating zones, and it is reviewed every six months by the safety committee."),
   ("Operating Zones", "Robot operating zones are marked with yellow floor lines and entry gates. Only trained operators wearing a high-visibility vest may enter an active zone, and they must carry a personal emergency stop fob at all times."),
   ("Speed Limits Near People", "When a person is detected within three metres, mobile robots automatically limit speed to 0.5 metres per second. Within one metre, the robot stops completely and waits until the path is clear for five seconds."),
   ("Incident Reporting", "Every robot incident, including near misses, must be reported in the incident system within 24 hours. The safety officer reviews each report and publishes corrective actions to the whole operations team."),
   ("Training Requirements", "New operators complete a two-day safety course and a supervised practical assessment before working alone in a robot zone. Refresher training is required every twelve months or after any incident involvement."),
   ("Lockout Tagout", "Before maintenance inside a robot cell, apply lockout tagout: isolate power, attach a personal lock and tag, and verify zero energy by attempting a start. Only the person who fitted the lock may remove it."),
 ], [
   ("How often is the warehouse robot safety policy reviewed?", "six months"),
   ("What must trained operators carry inside an active robot zone?", "emergency stop fob"),
   ("What speed do mobile robots limit to when a person is within three metres?", "0.5 metres per second"),
   ("Within what time must robot incidents be reported?", "24 hours"),
   ("How long is the new operator safety course?", "two-day"),
   ("Who may remove a lockout tagout lock?", "person who fitted the lock"),
 ]),
 "deployment-runbook": ("Robot Software Deployment Runbook", [
   ("Release Cadence", "Robot software releases ship every two weeks on Tuesday mornings. Each release is tagged in version control, built by the continuous integration pipeline, and published to the internal artefact registry with a signed checksum."),
   ("Staged Rollout", "Deployments roll out in stages: first to two canary robots for 24 hours, then to 25 percent of the fleet, and finally to the full fleet. Any stage can be paused if error rates rise above the alert threshold."),
   ("Rollback Procedure", "To roll back, select the previous release in the deployment console and press redeploy. Robots download the earlier package, restart their services, and report the restored version to the fleet manager within ten minutes."),
   ("Pre-Deployment Checks", "Before deployment, verify that unit tests pass, the simulation suite completes without collisions, and the changelog is approved by the release manager. Deployments are blocked automatically if test coverage falls below 80 percent."),
   ("Monitoring After Release", "For the first 48 hours after a release, monitor task success rate, emergency stop counts, and CPU temperature on the release dashboard. Page the on-call engineer if task success drops more than two percentage points."),
   ("Configuration Management", "Robot configuration lives in version-controlled YAML files, one per robot model. Changes require peer review, and the deployment pipeline validates every configuration against the schema before rollout begins."),
 ], [
   ("How often do robot software releases ship?", "every two weeks"),
   ("How long do canary robots run a new release before wider rollout?", "24 hours"),
   ("How quickly do robots report a restored version after rollback?", "ten minutes"),
   ("What test coverage level blocks deployments automatically?", "80 percent"),
   ("How long is a release monitored closely after shipping?", "48 hours"),
   ("Where does robot configuration live?", "version-controlled YAML"),
 ]),
 "data-platform": ("Robot Data Platform Overview", [
   ("Ingestion", "Robots stream telemetry to the data platform over MQTT, publishing joint states, battery levels, and task events every second. An ingestion service validates each message against a schema and writes it to partitioned storage."),
   ("Storage Layers", "Raw telemetry lands in object storage partitioned by date and robot identifier. Cleaned, deduplicated records are loaded into the warehouse, where analysts query them with SQL for fleet reporting and reliability analysis."),
   ("Data Quality Checks", "Hourly data quality jobs check for missing intervals, duplicate messages, and out-of-range sensor values. Records that fail validation are quarantined with a reason code instead of being silently dropped."),
   ("Retention", "Raw telemetry is retained for 13 months to support year-over-year comparisons. Aggregated hourly summaries are kept indefinitely, while camera images are retained for 30 days unless attached to an incident report."),
   ("Access Control", "Analysts access warehouse data through role-based permissions. Customer-identifiable fields are masked by default, and every query against production tables is logged with the user and timestamp."),
   ("Dashboards", "The fleet health dashboard refreshes every five minutes and shows task throughput, charging time, and fault counts per robot. Reliability engineers use it to spot degrading components before they fail."),
 ], [
   ("How do robots stream telemetry to the data platform?", "MQTT"),
   ("Where do cleaned deduplicated records get loaded for SQL analysis?", "warehouse"),
   ("What happens to records that fail data quality validation?", "quarantined"),
   ("How long is raw telemetry retained?", "13 months"),
   ("How are customer-identifiable fields handled for analysts?", "masked"),
   ("How often does the fleet health dashboard refresh?", "five minutes"),
 ]),
 "maintenance-guide": ("Preventive Maintenance Guide", [
   ("Maintenance Schedule", "Preventive maintenance is scheduled every 500 operating hours or every three months, whichever comes first. The maintenance system creates a work order automatically and reserves the robot out of the fleet schedule."),
   ("Lubrication", "Apply lithium grease to the arm joint bearings through the grease nipples until fresh grease appears at the seal. Over-greasing raises joint temperature, so use no more than 30 grams per joint."),
   ("Belt Inspection", "Inspect drive belts for cracks, fraying, and glazing. Replace any belt whose tension deflection exceeds 12 millimetres under moderate thumb pressure, and always replace belts in matched pairs."),
   ("Sensor Calibration", "Calibrate lidar and camera sensors after any collision or sensor replacement. The calibration routine uses a checkerboard target placed two metres from the robot and takes about fifteen minutes to complete."),
   ("Spare Parts", "Keep at least two spare drive motors, one controller board, and a full set of belts in the site store. Reorder when stock falls below the minimum level marked on the bin label."),
   ("Maintenance Records", "Record every maintenance action in the asset system with parts used, technician name, and downtime duration. Complete records are required for warranty claims and reliability analysis."),
 ], [
   ("How often is preventive maintenance scheduled?", "500 operating hours"),
   ("How much grease should be used per arm joint?", "30 grams"),
   ("What belt tension deflection means the belt must be replaced?", "12 millimetres"),
   ("When must lidar and camera sensors be calibrated?", "after any collision"),
   ("How many spare drive motors should the site store keep?", "two"),
   ("Why are complete maintenance records required?", "warranty claims"),
 ]),
 "leave-policy": ("Employee Leave Policy", [
   ("Annual Leave", "Full-time employees receive 24 days of annual leave per year, accrued monthly. Leave requests longer than five consecutive days should be submitted at least four weeks in advance for manager approval."),
   ("Sick Leave", "Employees may take up to 12 days of paid sick leave per year. For absences longer than three consecutive days, a medical certificate must be uploaded to the HR system within one week of returning."),
   ("Parental Leave", "Primary caregivers receive 26 weeks of paid parental leave, and secondary caregivers receive four weeks. Employees should notify HR at least eight weeks before the expected start date where possible."),
   ("Public Holidays", "The company observes all national public holidays at each office location. Employees required to work on a public holiday receive a compensatory day off within the following 60 days."),
   ("Carry Over", "Up to five unused annual leave days may be carried into the next year and must be used by the end of March. Carried days beyond that limit expire unless the HR director approves an exception."),
   ("Leave Approval", "Managers approve or decline leave requests within three working days. If a request is declined for operational reasons, the manager must propose alternative dates in the same conversation."),
 ], [
   ("How many days of annual leave do full-time employees receive?", "24 days"),
   ("How much paid sick leave is available per year?", "12 days"),
   ("How much paid parental leave do primary caregivers receive?", "26 weeks"),
   ("Within how many days must a compensatory day off be taken?", "60 days"),
   ("How many unused annual leave days can be carried over?", "five"),
   ("Within what time must managers approve or decline leave requests?", "three working days"),
 ]),
 "expense-policy": ("Travel and Expense Policy", [
   ("Booking Travel", "Book flights and hotels through the company travel portal at least 14 days before departure where possible. Economy class is standard for flights under six hours; premium economy requires director approval."),
   ("Meal Allowance", "Employees travelling for work may claim meal expenses up to 60 dollars per day with itemised receipts. Alcohol is not reimbursable, and group meals must list all attendees on the claim."),
   ("Mileage", "Personal vehicle mileage is reimbursed at 45 cents per kilometre for approved business travel. Record the start and end odometer readings and the business purpose for every journey claimed."),
   ("Submitting Claims", "Submit expense claims within 30 days of the expense date through the finance system, attaching receipts for every item over 25 dollars. Claims submitted after 90 days require finance director approval."),
   ("Approval Limits", "Managers may approve expenses up to 1000 dollars. Amounts above that require department head approval, and capital equipment purchases always go through the procurement process instead of expenses."),
   ("Corporate Cards", "Corporate cards are issued for frequent travellers and must be reconciled monthly. Personal purchases on a corporate card must be repaid within five working days of the statement date."),
 ], [
   ("How far in advance should travel be booked through the portal?", "14 days"),
   ("What is the daily meal expense limit while travelling?", "60 dollars"),
   ("At what rate is personal vehicle mileage reimbursed?", "45 cents per kilometre"),
   ("Within how many days must expense claims be submitted?", "30 days"),
   ("What expense amount can managers approve?", "1000 dollars"),
   ("How often must corporate cards be reconciled?", "monthly"),
 ]),
 "incident-response": ("Software Incident Response Guide", [
   ("Severity Levels", "Incidents are classified from severity one, a full fleet outage, to severity four, a minor defect with a workaround. Severity one and two incidents page the on-call engineer immediately, day or night."),
   ("On-Call Duties", "The on-call engineer acknowledges a page within 15 minutes and posts an initial status update within 30 minutes. If the incident is not understood within one hour, escalate to the engineering manager."),
   ("Communication", "During a major incident, post updates to the incident channel every 30 minutes even if there is no progress. Customer-facing updates are approved by the incident commander before publication."),
   ("Post-Incident Review", "Every severity one or two incident gets a blameless post-incident review within five working days. The review documents the timeline, root cause, and corrective actions with owners and due dates."),
   ("Rollback Authority", "The on-call engineer may roll back any deployment without additional approval when customer impact is suspected. Rolling back first and investigating second is the expected default during outages."),
   ("Incident Commander", "For severity one incidents, an incident commander coordinates responders, owns external communication, and decides when the incident is resolved. The commander role rotates among senior engineers."),
 ], [
   ("What does a severity one incident mean?", "full fleet outage"),
   ("How quickly must the on-call engineer acknowledge a page?", "15 minutes"),
   ("How often are updates posted during a major incident?", "every 30 minutes"),
   ("Within what time is a post-incident review held?", "five working days"),
   ("Who may roll back a deployment during customer impact?", "on-call engineer"),
   ("Who decides when a severity one incident is resolved?", "incident commander"),
 ]),
 "api-guide": ("Fleet API Developer Guide", [
   ("Authentication", "The fleet API uses OAuth 2.0 client credentials. Request a token from the identity service with your client identifier and secret, and include it as a bearer token in every API request header."),
   ("Rate Limits", "API clients are limited to 600 requests per minute per client. Exceeding the limit returns HTTP 429 with a Retry-After header indicating how many seconds to wait before retrying."),
   ("Task Endpoints", "Create a delivery task with POST to the tasks endpoint, including pickup and drop-off location identifiers. The response contains a task identifier used to poll status or subscribe to webhook events."),
   ("Webhooks", "Register a webhook URL to receive task status events such as assigned, picked up, delivered, and failed. Webhook payloads are signed with an HMAC signature that clients must verify before processing."),
   ("Pagination", "List endpoints return at most 100 items per page. Use the cursor value from the response links to fetch the next page; cursors remain valid for 24 hours."),
   ("Versioning", "The API is versioned in the URL path, for example v2. Deprecated versions are supported for at least twelve months after a successor is released, with migration guides published in the changelog."),
 ], [
   ("How does the fleet API authenticate clients?", "OAuth 2.0"),
   ("What is the API rate limit per client?", "600 requests per minute"),
   ("Which HTTP status is returned when the rate limit is exceeded?", "429"),
   ("How are webhook payloads secured?", "HMAC signature"),
   ("What is the maximum page size for list endpoints?", "100 items"),
   ("How long are deprecated API versions supported?", "twelve months"),
 ]),
}

# Paraphrased questions: wording deliberately differs from the documents.
HARD = [
 ("How heavy a load can the six-axis arm lift?", "robot-arm-manual", "6 kilogram"),
 ("What happens if I hit the big red button on the arm?", "robot-arm-manual", "100 milliseconds"),
 ("When does a robot stop taking jobs and go charge itself?", "battery-guide", "25 percent"),
 ("How should spare packs be kept during a long shutdown?", "battery-guide", "40 and 60 percent"),
 ("How fast can a mobile robot move when someone is nearby?", "safety-policy", "0.5 metres per second"),
 ("What paperwork is needed before fixing a robot inside its cell?", "safety-policy", "lockout tagout"),
 ("If a release breaks the fleet, how do we go back to the old version?", "deployment-runbook", "previous release"),
 ("What stops a release from shipping if quality is too low?", "deployment-runbook", "80 percent"),
 ("Where do analysts run SQL over cleaned robot records?", "data-platform", "warehouse"),
 ("How long do we keep camera pictures from the robots?", "data-platform", "30 days"),
 ("How often does a robot get serviced?", "maintenance-guide", "500 operating hours"),
 ("What target is used when recalibrating the cameras?", "maintenance-guide", "checkerboard"),
 ("Can I carry unused holidays into next year?", "leave-policy", "five"),
 ("Do I need a doctor note for a long sick absence?", "leave-policy", "medical certificate"),
 ("What can I claim for food while on a work trip?", "expense-policy", "60 dollars"),
 ("Who signs off a really large expense claim?", "expense-policy", "department head"),
 ("How fast must the person on call respond to a page?", "incident-response", "15 minutes"),
 ("Are incident reviews about blaming whoever caused it?", "incident-response", "blameless"),
 ("How do I authenticate against the fleet service?", "api-guide", "OAuth 2.0"),
 ("How do I fetch the next page of API results?", "api-guide", "cursor"),
 ("What is the arm's maximum reach in millimetres?", "robot-arm-manual", "900 millimetre"),
 ("How many charge cycles before a pack degrades noticeably?", "battery-guide", "2000"),
 ("What vest must operators wear in the robot area?", "safety-policy", "high-visibility"),
 ("How are robot settings files reviewed before rollout?", "deployment-runbook", "peer review"),
]

ABSTAIN = [
 "What is the purchase price of the Atlas-6 robot arm?",
 "Who is the chief executive officer of the company?",
 "What salary does a robot operator earn per month?",
 "Which customers bought robots last quarter?",
 "What is the warranty period for the Atlas-6 arm?",
 "How many employees work at the Bangalore office?",
 "What is the capital city of France?",
 "Who won the football world cup in 2022?",
 "How do I bake a chocolate cake at home?",
 "What is the current stock price of the company?",
 "Which movies are playing at the cinema this weekend?",
 "How many moons does the planet Jupiter have?",
 "What is the recipe for a spicy chicken curry?",
 "Who wrote the novel Pride and Prejudice?",
 "What is the weather forecast for tomorrow in London?",
 "How do I change a bicycle tyre inner tube?",
 "What year did humans first land on the Moon?",
 "Which airline offers the cheapest flights to Tokyo?",
]

def main():
    CORPUS.mkdir(parents=True, exist_ok=True)
    questions = []
    for doc_id, (title, sections, qa) in DOCS.items():
        lines = [f"# {title}", ""]
        for heading, body in sections:
            lines += [f"## {heading}", "", body, ""]
        (CORPUS / f"{doc_id}.md").write_text("\n".join(lines), encoding="utf-8")
        for q, kw in qa:
            questions.append({"question": q, "expected_doc": doc_id,
                              "answer_keyword": kw, "answerable": True})
    for q, doc_id, kw in HARD:
        questions.append({"question": q, "expected_doc": doc_id,
                          "answer_keyword": kw, "answerable": True,
                          "hard": True})
    for q in ABSTAIN:
        questions.append({"question": q, "expected_doc": None,
                          "answer_keyword": None, "answerable": False})
    out = ROOT / "data" / "eval_questions.json"
    out.write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"wrote {len(DOCS)} docs, {len(questions)} eval questions "
          f"({sum(q['answerable'] for q in questions)} answerable, "
          f"{sum(not q['answerable'] for q in questions)} abstention)")

if __name__ == "__main__":
    main()
