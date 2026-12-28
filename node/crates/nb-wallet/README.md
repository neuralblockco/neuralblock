# Using the NeuralBlock command-line wallet

Keep the wallet and recovery material in private locations. Use a trusted local terminal with logging and screen sharing disabled. Close other programs writing the same wallet before making changes. These commands do not change the network protocol or wallet file format.

## Change a password

Run `nb-wallet --wallet FILE change-password` for an encrypted v1 wallet. Enter the current password and then enter the new password twice. The wallet checks the entire encrypted payload by reopening it in memory before replacing the file. The addresses, keys and recovery phrase stay the same.

Verify the address list by reopening the wallet with `nb-wallet --wallet FILE list`. Keep the old password until you have verified the result. Existing backups, saved password files and external secret stores do not change. Changing the file password cannot protect keys or recovery words that someone already copied. A recovery phrase does not restore separately imported keys.

In automation, the current and new passwords come from NB_WALLET_PASSWORD and NB_WALLET_NEW_PASSWORD respectively. Prefer the terminal prompts. Environment variables can be visible to other processes. Never put secrets in command arguments, shell history, scripts or logs.

## Create, import and migrate

* Use `new` in a private terminal. Record the words offline and complete the prompts. Noninteractive mainnet and testnet creation now requires `new --phrase-file FILE` on Unix. Use a new file in a private directory on a filesystem that enforces Unix permissions. This file is **plaintext**, created with mode 0600. It may exist even if a later wallet write fails. Keep it separate from the wallet. Noninteractive regtest creation without a destination exports no words.
* Use `import` for a hidden key prompt. For automation, `import --stdin` reads one key line from a private pipe. Old commands that pass a key as an argument are rejected.
* On conversion, a legacy plain key file gets an encrypted v1 backup using the new password. Older encrypted formats keep their original encrypted backup. Check for pre-existing plaintext copies separately. Upgrading leaves them alone.

## Payments

Review the network, recipients, amounts, change and fee. Type SEND to broadcast or press Enter to cancel. Multisig signing requires SIGN and submission requires SEND. Unattended callers must explicitly supply `--yes` immediately after `send`, `multisig-sign` or `multisig-send`. Only use that flag if your automation independently approves the transaction.

## Node connection and balances

HTTP RPC accepts numeric loopback endpoints or localhost (mapped to 127.0.0.1). For a remote node use an authenticated SSH tunnel with a verified host key. For example, forward a local port with `ssh -N -L 127.0.0.1:17300:127.0.0.1:7352 user@node` and set `--rpc 127.0.0.1:17300` before the wallet command. Use the appropriate RPC cookie if required. Never expose the RPC service publicly.

Balance scans compare both the height and best block hash before and after reading outputs. If the tip changes during every attempt, retry once the node has settled. A consistent local scan cannot establish that another node has selected the same branch.
