from fiscle.config import all_fields, load_schema, load_settings


def test_schema_has_locked_fields():
    schema = load_schema()
    assert schema["document_types"] == ["PO", "GRN", "INVOICE"]
    assert len(all_fields(schema)) == 16
    assert "grand_total" in all_fields(schema)


def test_settings_load_and_rupee_roundtrip():
    s = load_settings()
    assert s["tolerances"]["rounding_rupees"] >= 0
    assert s["templates"]["test_unseen"] == [4, 5]
    assert "₹".encode("utf-8").decode("utf-8") == "₹"
