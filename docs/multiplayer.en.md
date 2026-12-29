# Multiplayer

[Русский](multiplayer.md) · [Home](../README.en.md)

Use the same engine release, game data, and active mods on both devices. Keep `network-version.txt` alongside `game.db`. The HD texture setting does not affect compatibility.

## Set up the connection

The player who creates the match hosts the server. The other player needs a **direct TCP connection** to the host's IPv4 address and port (`IP:port`). The default port is `7780`. The game doesn't use third-party services to connect players or support automatic port forwarding via UPnP.

If you're hosting, set your firewall to allow incoming TCP connections to the game on the chosen port.

- **Over the internet.** Give the other player your public IPv4 address and port. If you're behind a router, manually forward the chosen TCP port to the device running the game. For example, if its local address is `192.168.1.20`, use the rule `TCP 7780 → 192.168.1.20:7780`.
- **On the same local network.** Use the host's local IPv4 address. You don't need to forward a port on the router.
- **On one computer.** Use `127.0.0.1` for two instances of the game.

If your internet provider shares one public IPv4 address among multiple customers (CGNAT), forwarding a port on your router alone won't be enough. In that case, the player with a public IPv4 address and a port reachable from the internet can host the match.

## Start a match

1. On both devices, open **Network Game**.
2. On the host, choose the map, preparation mode, and port, then select **Create**.
3. On the second device, enter the host's IPv4 address and port in separate fields, then select **Connect**.

In preparation mode, each player selects squad members, equipment, and perks at their own base. The host sets the squad size from 1 to 6, starting level from 1 to 20, and supply level from 1 to 14. The battle starts when both players select **Ready**. To start a quick match, turn off preparation when creating the match.

[Play against an LLM agent](agent-play.en.md)
