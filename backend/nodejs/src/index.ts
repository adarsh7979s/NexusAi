import { ensureDemoUser } from "./auth";
import { createGatewayApp } from "./app";
import { config } from "./config";

const { app, db } = createGatewayApp();

if (config.enableDemoMode) {
  ensureDemoUser(db);
}

const server = app.listen(config.port, () => {
  console.log(`Nexus AI Gateway listening on http://0.0.0.0:${config.port}`);
});

function shutdown() {
  server.close(() => {
    db.close();
    process.exit(0);
  });
}

process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);
