const password = document.querySelector("#demo-password");
const toggle = document.querySelector("[data-obscura-id='password-toggle']");
const actionStatus = document.querySelector("#demo-action-status");

toggle?.addEventListener("click", () => {
  const visible = password.type === "text";
  password.type = visible ? "password" : "text";
  toggle.setAttribute("aria-pressed", String(!visible));
  toggle.setAttribute("aria-label", visible ? "Show password" : "Hide password");
});

for (const action of document.querySelectorAll("[data-obscura-id='update-profile'], [data-obscura-id='save-changes']")) {
  action.addEventListener("click", () => {
    actionStatus.textContent = `${action.textContent.trim()} executed locally.`;
    actionStatus.dataset.state = "complete";
  });
}
