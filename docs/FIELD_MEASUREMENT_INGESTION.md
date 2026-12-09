# Field measurement ingestion

This increment imports **meter-exported observations** into the existing provenance-aware ledger. It does not connect to a meter, poll hardware, or generate readings.

## CSV contract

UTF-8 CSV header (column order is flexible):

```csv
observationId,observedAt,meterId,channel,source,metric,value,uncertaintyPct,calibrationStatus,calibrationDueAt
sample-001,2026-12-03T12:00:00.000Z,meter-serial-01,dc-input,compute,active_power_w,42.5,1.2,in_date,2027-01-01T00:00:00.000Z
```

Required columns: `observationId`, `observedAt`, `meterId`, `channel`, `source`, `metric`, `value`, `uncertaintyPct`, `calibrationStatus`.

Allowed sources: photovoltaic, wind, battery, compute, grid, other. Metrics: active_power_w or energy_wh. Calibration status: in_date, expired, unknown. Timestamps must be ISO-8601 UTC with millisecond precision accepted by the ledger.

The importer hashes the exact UTF-8 CSV text with SHA-256 and attaches the digest and source row number to each ledger record. Preserve the original vendor export unchanged alongside the ledger; the digest provides a verifiable link to those bytes. Imports append sequentially; use one importer process per ledger file.

## Classification and limitations

An imported row is only as trustworthy as the source meter and export. The importer does not certify the meter, validate calibration certificates, establish a physical measurement boundary, infer missing samples, or convert a vendor's proprietary export schema. Operator-provided uncertainty and calibration fields remain operator assertions until independently checked.

Do not combine model estimates, simulator telemetry, and meter observations in the same reporting series without explicit evidence-class labels. Do not connect this ingestion path to mains, high-voltage DC, battery packs, or protective controls.

## Next required hardware details

Before building a direct adapter, record the exact meter make/model, interface (USB, serial, Modbus, Ethernet, vendor CSV), output format, and the rated/isolated measurement range. Use read-only acquisition and correctly rated isolated instrumentation.
