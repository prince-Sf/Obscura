/** Cross-browser adapter for the privileged visible-tab screenshot API. */
export async function captureVisibleTab(
  extensionApi: ExtensionBrowserApi,
  windowId?: number,
): Promise<string> {
  const dataUrl = await extensionApi.tabs.captureVisibleTab(windowId, { format: "png" });
  if (typeof dataUrl !== "string" || !/^data:image\/(?:png|jpeg);base64,/i.test(dataUrl)) {
    throw new Error("The browser returned an invalid screenshot.");
  }
  return dataUrl;
}
