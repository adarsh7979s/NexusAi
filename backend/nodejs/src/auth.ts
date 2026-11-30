import crypto from "node:crypto";
import { NextFunction, Request, Response } from "express";
import jwt, { SignOptions } from "jsonwebtoken";
import { config } from "./config";
import { GatewayDatabase, UserRow } from "./db";

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  role: string;
  isDemo: boolean;
}

export interface AuthenticatedRequest extends Request {
  user?: AuthUser;
}

export function hashPassword(password: string): string {
  const salt = crypto.randomBytes(16).toString("hex");
  const derived = crypto.scryptSync(password, salt, 64).toString("hex");
  return `${salt}:${derived}`;
}

export function verifyPassword(password: string, storedHash: string): boolean {
  const [salt, keyHex] = storedHash.split(":");
  if (!salt || !keyHex) return false;
  const keyBuffer = Buffer.from(keyHex, "hex");
  const derivedBuffer = crypto.scryptSync(password, salt, 64);
  if (keyBuffer.length !== derivedBuffer.length) return false;
  return crypto.timingSafeEqual(keyBuffer, derivedBuffer);
}

export function signToken(user: AuthUser): string {
  const options: SignOptions = {
    expiresIn: config.jwtExpiresIn as SignOptions["expiresIn"],
    subject: user.id,
  };
  return jwt.sign(
    {
      name: user.name,
      email: user.email,
      role: user.role,
      isDemo: user.isDemo,
    },
    config.jwtSecret,
    options
  );
}

export function verifyToken(token: string): AuthUser {
  const payload = jwt.verify(token, config.jwtSecret) as jwt.JwtPayload;
  if (!payload.sub) {
    throw new Error("Invalid token subject");
  }
  return {
    id: payload.sub,
    name: String(payload.name || ""),
    email: String(payload.email || ""),
    role: String(payload.role || "member"),
    isDemo: Boolean(payload.isDemo),
  };
}

export function toAuthUser(row: UserRow): AuthUser {
  return {
    id: row.id,
    name: row.name,
    email: row.email,
    role: row.role,
    isDemo: Boolean(row.is_demo),
  };
}

export function createRequireAuth(db: GatewayDatabase) {
  return (req: AuthenticatedRequest, res: Response, next: NextFunction): void => {
    const authHeader = req.headers.authorization;
    const token =
      authHeader && authHeader.startsWith("Bearer ")
        ? authHeader.slice(7).trim()
        : undefined;

    if (!token) {
      res.status(401).json({ error: "Authentication required" });
      return;
    }

    try {
      const decoded = verifyToken(token);
      const user = db.findUserById(decoded.id);
      if (!user) {
        res.status(401).json({ error: "User account no longer active" });
        return;
      }
      req.user = toAuthUser(user);
      next();
    } catch {
      res.status(401).json({ error: "Invalid or expired session token" });
    }
  };
}

export function ensureDemoUser(db: GatewayDatabase): UserRow {
  const existing = db.findUserByEmail(config.demoUserEmail);
  if (existing) {
    return existing;
  }
  const initialPassword =
    config.demoUserPassword || crypto.randomBytes(24).toString("hex");
  return db.createUser({
    id: "user_demo_nexusai",
    name: config.demoUserName,
    email: config.demoUserEmail,
    password_hash: hashPassword(initialPassword),
    role: "member",
    is_demo: 1,
    created_at: new Date().toISOString(),
  });
}
