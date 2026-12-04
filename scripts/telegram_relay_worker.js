// Cloudflare Worker that relays Telegram sendMessage calls.
// Hugging Face Spaces block api.telegram.org, so the Space calls this Worker instead.
// Deploy: Cloudflare dashboard > Workers & Pages > Create > "Hello World" Worker > Edit code,
// paste this file, Deploy, then set TELEGRAM_API_BASE on the Space to the Worker URL.
// Only POST /bot<token>/sendMessage is forwarded; the bot token in the path still authenticates.

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (request.method !== "POST" || !/^\/bot\d+:[\w-]+\/sendMessage$/.test(url.pathname)) {
      return new Response("Not found", { status: 404 });
    }
    return fetch("https://api.telegram.org" + url.pathname, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: await request.text(),
    });
  },
};
