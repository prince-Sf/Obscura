import assert from "node:assert/strict";
import test from "node:test";

import { collectLocalPiiRegions } from "../dist/privacy/pii.js";
import { scaleRedactionBox } from "../dist/privacy/redact.js";
import { executeSafeAgentAction, validateAgentAction } from "../dist/actions/safe-action.js";

class FakeElement {
  constructor(tagName, attributes, rectangle = { x: 10, y: 10, width: 120, height: 32 }) {
    this.tagName = tagName.toUpperCase();
    this.attributes = new Map(Object.entries(attributes));
    this.rectangle = { ...rectangle, left: rectangle.x, top: rectangle.y, right: rectangle.x + rectangle.width, bottom: rectangle.y + rectangle.height };
    this.parentElement = null;
    this.textContent = attributes.text ?? "";
    this.dataset = {};
    if (attributes["data-obscura-id"]) this.dataset.obscuraId = attributes["data-obscura-id"];
    this.clicked = false;
  }
  getAttribute(name) { return this.attributes.get(name) ?? null; }
  hasAttribute(name) { return this.attributes.has(name); }
  getBoundingClientRect() { return this.rectangle; }
  click() { this.clicked = true; }
  dispatchEvent() {}
}

class FakeDocument {
  constructor(elements) {
    this.elements = elements;
    this.defaultView = {
      innerWidth: 1024,
      innerHeight: 768,
      getComputedStyle: () => ({ display: "block", visibility: "visible", opacity: "1" }),
      scrollBy: () => {},
    };
  }
  querySelectorAll(selector) {
    if (selector.includes("input") || selector.includes("textarea")) return this.elements;
    return this.elements.filter((element) => element.getAttribute("data-obscura-id"));
  }
}

test("local PII detector returns regions without values, including visible password semantics", () => {
  const password = new FakeElement("input", { type: "text", "data-obscura-pii": "password", value: "Obscura-Demo-2026!" });
  const email = new FakeElement("input", { type: "email", value: "demo@example.test" }, { x: 20, y: 60, width: 200, height: 32 });
  const documentRef = new FakeDocument([password, email]);
  const regions = collectLocalPiiRegions(documentRef);

  assert.deepEqual(regions.map((region) => region.type), ["password", "email"]);
  assert.equal(JSON.stringify(regions).includes("Obscura-Demo-2026"), false);
  assert.deepEqual(regions[0].bbox, { x: 10, y: 10, width: 120, height: 32 });
});

test("local redaction maps viewport boxes to screenshot pixels and clamps them", () => {
  assert.deepEqual(
    scaleRedactionBox({ x: -10, y: 20, width: 80, height: 40 }, 800, 600, 1600, 1200),
    { x: 0, y: 40, width: 140, height: 80 },
  );
  const source = JSON.stringify({ secret: "synthetic-secret" });
  assert.equal(source.includes("REDACTED"), false);
});

function contextFor(button) {
  return {
    schemaVersion: "1.1",
    timestamp: "2026-09-05T00:00:00.000Z",
    viewport: { width: 1024, height: 768, devicePixelRatio: 1 },
    page: { origin: "http://127.0.0.1:4173" },
    elements: [{
      id: "obscura-element-001",
      obscuraId: "update-profile",
      type: "button",
      role: "button",
      label: "Update Profile",
      bbox: { x: 10, y: 10, width: 120, height: 32 },
      coordinates: { centerX: 70, centerY: 26 },
      visible: true,
      enabled: true,
      sensitive: false,
      sensitivityType: null,
      confidence: 0,
      source: "dom",
    }],
    detections: [],
    visualDetections: [],
    privacy: {
      captureScope: "visible-viewport-dom",
      rawInputValuesIncluded: false,
      rawScreenshotIncluded: false,
      rawScreenshotPersisted: false,
      externalTransmissionAllowed: false,
      visualContextTransmissionAllowed: false,
    },
  };
}

test("safe action validator rejects arbitrary selectors and executes stable demo IDs", () => {
  const button = new FakeElement("button", { "data-obscura-id": "update-profile", text: "Update Profile" });
  const documentRef = new FakeDocument([button]);
  const context = contextFor(button);

  assert.throws(() => validateAgentAction({ action: "click", target: { type: "text", value: "#update-profile" }, text: null, amount: null, reason: "test" }, context));
  const result = executeSafeAgentAction({ action: "click", target: { type: "obscura_id", value: "update-profile" }, text: null, amount: null, reason: "test" }, context, documentRef);
  assert.equal(result.ok, true);
  assert.equal(button.clicked, true);
});

test("safe action validator bounds scrolling and typing", () => {
  const context = contextFor(new FakeElement("button", {}));
  assert.throws(() => validateAgentAction({ action: "scroll", target: null, text: null, amount: 801, reason: "test" }, context));
  assert.throws(() => validateAgentAction({ action: "type", target: { type: "obscura_id", value: "update-profile" }, text: "x", amount: null, reason: "test" }, context));
});
