# Fleet API Developer Guide

## Authentication

The fleet API uses OAuth 2.0 client credentials. Request a token from the identity service with your client identifier and secret, and include it as a bearer token in every API request header.

## Rate Limits

API clients are limited to 600 requests per minute per client. Exceeding the limit returns HTTP 429 with a Retry-After header indicating how many seconds to wait before retrying.

## Task Endpoints

Create a delivery task with POST to the tasks endpoint, including pickup and drop-off location identifiers. The response contains a task identifier used to poll status or subscribe to webhook events.

## Webhooks

Register a webhook URL to receive task status events such as assigned, picked up, delivered, and failed. Webhook payloads are signed with an HMAC signature that clients must verify before processing.

## Pagination

List endpoints return at most 100 items per page. Use the cursor value from the response links to fetch the next page; cursors remain valid for 24 hours.

## Versioning

The API is versioned in the URL path, for example v2. Deprecated versions are supported for at least twelve months after a successor is released, with migration guides published in the changelog.
