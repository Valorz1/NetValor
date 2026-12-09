import assert from "node:assert/strict";
import { test } from "node:test";
import { validate } from "./validate.ts";

test("accepts a valid username and password", () => {
  assert.deepEqual(validate("alex_1", "correct horse battery"), {});
});

test("rejects bad usernames", () => {
  for (const name of ["al", "Alex", "-alex", "a".repeat(33), "alex smith"]) {
    assert.ok(validate(name, "correct horse battery").username, name);
  }
});

test("rejects bad passwords", () => {
  assert.match(validate("alex", "elevenchars").password ?? "", /at least 12/); // 11 characters
  assert.match(validate("alex", "aaabbbaaabbb").password ?? "", /too simple/);
  assert.match(validate("alexalexalex", "AlexAlexAlex").password ?? "", /same as your username/);
  assert.match(validate("alex", "x1".repeat(65)).password ?? "", /128/);
});
