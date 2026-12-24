from core.db_maintenance import RETENTION


def test_financial_records_are_never_pruned():
    for table in RETENTION:
        assert not any(w in table for w in ("trades", "position", "advice", "proposal")), table
