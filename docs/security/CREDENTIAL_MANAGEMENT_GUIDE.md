# Managing credentials

Where secrets are kept: `docs/security/SECURITY_ARCHITECTURE.md`. Commands run in the repository root on the host.

Never send a key by chat, mail or issue, and never write one into a file in this repository.

## Add or change a key

Page `/credentials` (admin). Saved values are shown masked only. Restart the module that uses the key.

For a key that already exists, also:

```bash
docker compose exec trading-bot python scripts/update_credential.py --list
docker compose exec trading-bot python scripts/update_credential.py KEY_NAME      # asks for the value
```

Do not use `--value`: it leaves the secret in the shell history.

A key can also be put in `.env`; the database wins when both exist. `scripts/migrate_credentials_to_db.py --dry-run`
shows which `.env` keys would be moved into the database, without the option it moves them.
`scripts/force_reimport_credentials.py` overwrites stored values with those from `.env`.

Several accounts of one RPC provider: `docs/RPC_API_KEYS_GUIDE.md`.

## Replace a wallet

1. Pause the modules that use it. Close their positions, or note them.
2. Make the new wallet on a machine you trust. For Solana, `scripts/generate_solana_wallet.py` prints a new key: run it
   where nobody reads along.
3. Store the new key, restart, and check the address on `/wallet-balances`.
4. Send a small test amount, then the rest.
5. Never reuse a wallet whose key may have leaked.

EVM modules share `PRIVATE_KEY`, Solana modules share `SOLANA_PRIVATE_KEY` or have their own `SOLANA_MODULE_PRIVATE_KEY`,
and Polymarket uses `POLYMARKET_PRIVATE_KEY`.

## Rotate the encryption key

When it may have leaked, or when somebody with server access leaves. If it leaked together with the database, the keys
inside are leaked too: rotate those first.

```bash
./scripts/full_backup.sh
cp -p .encryption_key .encryption_key.old
docker compose stop trading-bot
rotate() {
  docker compose run --rm -e RUN_AS_ROOT=1 -v "$PWD/.encryption_key:/host.key" \
    trading-bot scripts/rotate_encryption_key.py --key-file /host.key "$@"
}
rotate            # checks that every value can be decrypted; changes nothing
rotate --apply    # new key, everything re-encrypted in one transaction
docker compose up -d
```

Afterwards open `/credentials`, check one module, and store the new key in your safe place. Delete
`.encryption_key.old` when no backup made with it is needed any more.

If something goes wrong, stop the bot, put `.encryption_key.old` back, and restore the backup.

## Clean up after a leak

1. Revoke the key at the provider first, then store a new one here.
2. Look at the account for use you do not know.
3. Rewriting git history does not make a leaked key safe again.
4. Remove old container images that contain secrets: `docs/DEPLOYMENT_GUIDE.md` section 7.

## Problems

| Message | Cause |
|---|---|
| Cannot decrypt, key mismatch | The value was stored with another encryption key. Put the right key back, or enter the credential again |
| Encryption key not loaded | `.encryption_key` is missing or empty on the host. `ls -l .encryption_key`, then restart |
| Key not found | Not stored under that exact name. Look at `update_credential.py --list` |
| Wallet error "non-hexadecimal" | An EVM key must be 64 hex digits. A Solana key is base58 |
