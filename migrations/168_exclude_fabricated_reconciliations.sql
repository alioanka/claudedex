-- The dashboard's former "reconcile" buttons closed open positions with a
-- randomly drawn profit or loss. Those rows are kept for audit but are not
-- results: tag them so no statistic counts them.
DO $$
DECLARE
    t TEXT;
BEGIN
    -- trades is created by the DEX process, so it can be missing here.
    FOREACH t IN ARRAY ARRAY['copytrading_trades', 'trades'] LOOP
        IF to_regclass('public.' || t) IS NOT NULL THEN
            EXECUTE format($q$
                UPDATE public.%I
                SET metadata = metadata || '{"excluded": true, "excluded_reason": "random reconcile pnl"}'::jsonb
                WHERE jsonb_typeof(metadata) = 'object'
                  AND metadata->>'reconciled' = 'true'
                  AND metadata->>'excluded' IS NULL$q$, t);
        END IF;
    END LOOP;
END $$;
