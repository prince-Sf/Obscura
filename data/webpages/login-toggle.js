const passwordInput = document.querySelector("#password");
const toggleButton = document.querySelector("#toggle-password");

if (passwordInput && toggleButton) {
  toggleButton.addEventListener("click", () => {
    const isCurrentlyHidden = passwordInput.type === "password";
    passwordInput.type = isCurrentlyHidden ? "text" : "password";
    toggleButton.setAttribute("aria-label", isCurrentlyHidden ? "Hide password" : "Show password");
    toggleButton.setAttribute("aria-pressed", String(isCurrentlyHidden));
  });
}

