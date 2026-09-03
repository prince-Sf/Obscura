import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

import { collectScreenContext } from "../dist/perception/dom-perception.js";

class FakeElement {
  constructor(tagName, attributes = {}, rectangle = {}, textContent = "", styles = {}) {
    this.tagName = tagName.toUpperCase();
    this.attributes = new Map(Object.entries(attributes));
    this.rectangle = {
      x: rectangle.x ?? 10,
      y: rectangle.y ?? 10,
      width: rectangle.width ?? 100,
      height: rectangle.height ?? 24,
    };
    this.rectangle.left = this.rectangle.x;
    this.rectangle.top = this.rectangle.y;
    this.rectangle.right = this.rectangle.x + this.rectangle.width;
    this.rectangle.bottom = this.rectangle.y + this.rectangle.height;
    this.textContent = textContent;
    this.styles = styles;
    this.listeners = new Map();
    this.parentElement = null;
    this.ownerDocument = null;
  }

  get type() {
    return this.getAttribute("type") ?? "text";
  }

  set type(value) {
    this.attributes.set("type", value);
  }

  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }

  hasAttribute(name) {
    return this.attributes.has(name);
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  addEventListener(name, callback) {
    this.listeners.set(name, callback);
  }

  getBoundingClientRect() {
    return this.rectangle;
  }
}

class FakeDocument {
  constructor(elements) {
    this.elements = elements;
    for (const element of elements) element.ownerDocument = this;
    this.defaultView = {
      innerWidth: 1024,
      innerHeight: 768,
      devicePixelRatio: 1,
      getComputedStyle: (element) => ({
        display: element.styles.display ?? "block",
        visibility: element.styles.visibility ?? "visible",
        opacity: element.styles.opacity ?? "1",
      }),
    };
    this.location = { origin: "http://127.0.0.1:4173" };
  }

  querySelectorAll(selector) {
    if (selector === "label") {
      return this.elements.filter((element) => element.tagName === "LABEL");
    }
    return this.elements;
  }

  querySelector(selector) {
    if (selector.startsWith("#")) {
      return this.elements.find((element) => element.getAttribute("id") === selector.slice(1)) ?? null;
    }
    return null;
  }

  getElementById(id) {
    return this.elements.find((element) => element.getAttribute("id") === id) ?? null;
  }
}

function fixtureDocument() {
  const elements = [
    new FakeElement("h1", {}, { x: 20, y: 20, width: 180, height: 32 }, "Synthetic sign in"),
    new FakeElement("form", { id: "login-form" }, { x: 20, y: 70, width: 420, height: 300 }),
    new FakeElement("label", { for: "username" }, { x: 20, y: 80, width: 100, height: 20 }, "Username"),
    new FakeElement("input", {
      id: "username",
      name: "username",
      type: "text",
      autocomplete: "username",
      value: "synthetic_user_001",
    }, { x: 20, y: 100, width: 280, height: 30 }),
    new FakeElement("label", { for: "email" }, { x: 20, y: 140, width: 100, height: 20 }, "Email address"),
    new FakeElement("input", {
      id: "email",
      name: "email",
      type: "email",
      value: "synthetic.user@example.invalid",
    }, { x: 20, y: 160, width: 280, height: 30 }),
    new FakeElement("label", { for: "password" }, { x: 20, y: 200, width: 100, height: 20 }, "Password"),
    new FakeElement("input", {
      id: "password",
      name: "password",
      type: "password",
      value: "synthetic-password-value",
    }, { x: 20, y: 220, width: 280, height: 30 }),
    new FakeElement("label", { for: "phone" }, { x: 20, y: 260, width: 100, height: 20 }, "Phone number"),
    new FakeElement("input", {
      id: "phone",
      name: "phone",
      type: "tel",
      value: "+91 90000 00001",
    }, { x: 20, y: 280, width: 280, height: 30 }),
    new FakeElement("button", { id: "login" }, { x: 20, y: 330, width: 120, height: 34 }, "Log in"),
    new FakeElement("input", {
      id: "hidden-token",
      type: "hidden",
      value: "raw-hidden-token",
    }, { x: 0, y: 0, width: 0, height: 0 }),
    new FakeElement("button", { id: "hidden-button" }, { x: 20, y: 400, width: 120, height: 34 }, "Hidden", { display: "none" }),
    new FakeElement("a", { href: "/offscreen" }, { x: -500, y: 10, width: 100, height: 20 }, "Offscreen"),
  ];
  return new FakeDocument(elements);
}

test("collects visible controls with stable IDs and viewport boxes", () => {
  const documentRef = fixtureDocument();
  const timestamp = new Date("2026-08-31T12:00:00.000Z");
  const context = collectScreenContext(documentRef, timestamp);

  assert.equal(context.schemaVersion, "1.1");
  assert.equal(context.timestamp, timestamp.toISOString());
  assert.equal(context.viewport.width, 1024);
  assert.ok(context.elements.length > 0);
  assert.ok(context.elements.every((element) => /^obscura-element-\d{3}$/.test(element.id)));
  assert.deepEqual(context.elements[0].bbox, { x: 20, y: 20, width: 180, height: 32 });
  assert.deepEqual(context.elements[0].coordinates, { centerX: 110, centerY: 36 });
  assert.equal(context.elements.some((element) => element.label === "Hidden"), false);
  assert.equal(context.elements.some((element) => element.label === "Offscreen"), false);
});

test("classifies semantic sensitive fields without serializing their values", () => {
  const context = collectScreenContext(fixtureDocument());
  const byType = (type) => context.elements.find((element) => element.type === type);

  assert.equal(byType("password").sensitive, true);
  assert.equal(byType("password").sensitivityType, "password");
  assert.equal(byType("email").sensitivityType, "email");
  assert.equal(byType("telephone").sensitivityType, "telephone");
  assert.equal(byType("button").sensitive, false);
  assert.equal(context.detections.length, 4);
  assert.equal(context.privacy.rawInputValuesIncluded, false);
  assert.equal(context.privacy.externalTransmissionAllowed, false);

  const serialized = JSON.stringify(context);
  for (const rawValue of [
    "synthetic_user_001",
    "synthetic.user@example.invalid",
    "synthetic-password-value",
    "+91 90000 00001",
    "raw-hidden-token",
  ]) {
    assert.equal(serialized.includes(rawValue), false, `raw value leaked: ${rawValue}`);
  }
});

test("keeps element IDs stable across repeated captures", () => {
  const documentRef = fixtureDocument();
  const first = collectScreenContext(documentRef);
  const second = collectScreenContext(documentRef);
  assert.deepEqual(
    second.elements.map((element) => element.id),
    first.elements.map((element) => element.id),
  );
});

test("extracts every supported visible DOM element category", () => {
  const documentRef = new FakeDocument([
    new FakeElement("button", {}, { x: 10, y: 10 }),
    new FakeElement("a", { href: "/home" }, { x: 10, y: 45 }),
    new FakeElement("input", { type: "text" }, { x: 10, y: 80 }),
    new FakeElement("input", { type: "password" }, { x: 10, y: 115 }),
    new FakeElement("input", { type: "email" }, { x: 10, y: 150 }),
    new FakeElement("input", { type: "tel" }, { x: 10, y: 185 }),
    new FakeElement("textarea", {}, { x: 10, y: 220 }),
    new FakeElement("select", {}, { x: 10, y: 255 }),
    new FakeElement("input", { type: "checkbox" }, { x: 10, y: 290 }),
    new FakeElement("input", { type: "radio" }, { x: 10, y: 325 }),
    new FakeElement("img", { alt: "Synthetic logo" }, { x: 10, y: 360 }),
    new FakeElement("h2", {}, { x: 10, y: 395 }, "Section"),
    new FakeElement("label", {}, { x: 10, y: 430 }, "Label"),
    new FakeElement("form", {}, { x: 10, y: 465 }),
    new FakeElement("div", { role: "button" }, { x: 10, y: 500 }, "Custom action"),
    new FakeElement("div", { role: "tab" }, { x: 10, y: 535 }, "Overview"),
  ]);
  const context = collectScreenContext(documentRef);

  for (const type of [
    "button",
    "link",
    "text-input",
    "password",
    "email",
    "telephone",
    "textarea",
    "select",
    "checkbox",
    "radio",
    "image",
    "heading",
    "label",
    "form",
    "interactive",
  ]) {
    assert.ok(context.elements.some((element) => element.type === type), `missing type: ${type}`);
  }
});

test("classifies the requested semantic sensitivity categories from metadata only", () => {
  const documentRef = new FakeDocument([
    new FakeElement("input", { autocomplete: "one-time-code" }),
    new FakeElement("input", { name: "pin" }),
    new FakeElement("input", { name: "card_number" }),
    new FakeElement("input", { name: "cvv" }),
    new FakeElement("input", { name: "bank_account" }),
    new FakeElement("input", { name: "upi_id" }),
    new FakeElement("input", { name: "api_key" }),
    new FakeElement("input", { name: "auth_token" }),
    new FakeElement("input", { name: "name" }),
    new FakeElement("input", { autocomplete: "street-address" }),
    new FakeElement("input", { autocomplete: "bday" }),
  ]);

  const context = collectScreenContext(documentRef);
  const sensitivityTypes = new Set(context.elements.map((element) => element.sensitivityType));

  for (const expected of [
    "otp",
    "pin",
    "payment_card",
    "cvv",
    "bank_account",
    "upi_id",
    "api_key",
    "auth_token",
    "name",
    "address",
    "date_of_birth",
  ]) {
    assert.equal(sensitivityTypes.has(expected), true, `missing sensitivity type: ${expected}`);
  }
  assert.equal(context.elements.every((element) => element.sensitive), true);
});

test("preserves safe state metadata without exposing field values", () => {
  const documentRef = new FakeDocument([
    new FakeElement("button", {
      id: "expand",
      disabled: "",
      "aria-label": "Expand synthetic panel",
      "aria-expanded": "true",
      "aria-controls": "synthetic-panel",
    }),
    new FakeElement("div", { id: "synthetic-panel", role: "region" }),
  ]);

  const context = collectScreenContext(documentRef);
  const expand = context.elements.find((element) => element.label === "Expand synthetic panel");

  assert.equal(expand?.enabled, false);
  assert.equal(expand?.aria.expanded, true);
  assert.equal(expand?.aria.controls, "synthetic-panel");
  assert.equal(JSON.stringify(context).includes("value"), false);
});

test("visible password toggle keeps the raw password out of ScreenContext", async () => {
  const passwordInput = new FakeElement("input", {
    id: "password",
    name: "password",
    type: "password",
    autocomplete: "current-password",
    value: "synthetic-visible-password",
  });
  const toggleButton = new FakeElement("button", { id: "toggle-password" });
  const documentRef = new FakeDocument([passwordInput, toggleButton]);
  const script = await readFile(new URL("../../data/webpages/login-toggle.js", import.meta.url), "utf8");
  vm.runInNewContext(script, { document: documentRef });

  assert.equal(passwordInput.type, "password");
  toggleButton.listeners.get("click")();
  assert.equal(passwordInput.type, "text");
  assert.equal(toggleButton.getAttribute("aria-label"), "Hide password");

  const context = collectScreenContext(documentRef);
  const passwordElement = context.elements.find((element) => element.sensitivityType === "password");
  assert.equal(passwordElement?.sensitive, true);
  assert.equal(passwordElement?.sensitivityType, "password");
  assert.equal(JSON.stringify(context).includes("synthetic-visible-password"), false);

  toggleButton.listeners.get("click")();
  assert.equal(passwordInput.type, "password");
  assert.equal(toggleButton.getAttribute("aria-label"), "Show password");
});

test("synthetic password control has an accessible button contract", async () => {
  const html = await readFile(new URL("../../data/webpages/login.html", import.meta.url), "utf8");

  assert.match(html, /<button[^>]+id="toggle-password"[^>]+type="button"/);
  assert.match(html, /aria-label="Show password"/);
  assert.match(html, /aria-controls="password"/);
  assert.match(html, /aria-pressed="false"/);
  assert.match(html, /<svg[^>]+aria-hidden="true"/);
  assert.match(html, /<img[^>]+alt="Synthetic security emblem"/);
  assert.match(html, /class="decorative-panel"[^>]+aria-hidden="true"/);
});

test("DOM perception has no context transport or sensitive logging path", async () => {
  const perceptionSource = await readFile(new URL("../dist/perception/dom-perception.js", import.meta.url), "utf8");

  assert.equal(/\b(fetch|XMLHttpRequest|sendBeacon|WebSocket)\b/.test(perceptionSource), false);
  assert.equal(/console\.(log|info|warn|error)/.test(perceptionSource), false);
  assert.equal(perceptionSource.includes(".value"), false);
});
