# Enterprise SSO SAML 2.0 & OIDC Assertion Diagnostics

## Overview
Identity Broker bridges corporate Okta/ADFS Identity Providers (IdPs) with internal OAuth2/OIDC microservices.

## Assertion Failure Codes
| Code | Protocol | Symptom | Resolution |
| --- | --- | --- | --- |
| SAML_AUD_401 | SAML 2.0 | `<AudienceRestriction>` URI mismatch (`https://sso.corp/sp` vs `https://sso.corp/sp/v2`) | Align SP EntityID in IdP metadata XML and clear IdP metadata cache |
| SAML_SKEW_408 | SAML 2.0 | `NotBefore` timestamp rejected due to clock drift > 120 seconds | Sync NTP daemon (`chronyc makestep`) and configure `allowed_clock_skew_sec=180` |
| OIDC_PKCE_4007 | OIDC | `code_verifier` SHA-256 digest does not match authorization request `code_challenge` | Enforce `S256` method and disable double-URL encoding on callback proxy |

## Token Binding
Access tokens carry `amr=["mfa","hwk"]` claims when hardware FIDO2 verification is enforced.
