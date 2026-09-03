/** Minimal cross-browser WebExtension types used in Phase 1.
 *
 * Keeping this surface local avoids coupling the first build to a browser
 * vendor package. It can be replaced with @types/chrome when the extension
 * starts using more browser APIs.
 */

interface ExtensionTab {
  id?: number;
  windowId?: number;
}

interface ExtensionRuntime {
  onInstalled: {
    addListener(listener: () => void): void;
  };
  onMessage: {
    addListener(
      listener: (
        message: unknown,
        sender: { tab?: ExtensionTab },
        sendResponse: (response: unknown) => void,
      ) => boolean | void,
    ): void;
  };
  sendMessage(message: unknown): Promise<unknown>;
  getManifest(): { version?: string };
  getURL(path: string): string;
}

interface ExtensionTabs {
  query(queryInfo: {
    active?: boolean;
    currentWindow?: boolean;
  }): Promise<ExtensionTab[]>;
  sendMessage(tabId: number, message: unknown): Promise<unknown>;
  captureVisibleTab(
    windowId?: number,
    options?: { format?: "png" | "jpeg"; quality?: number },
  ): Promise<string>;
}

interface ExtensionBrowserApi {
  runtime: ExtensionRuntime;
  tabs: ExtensionTabs;
}

declare const chrome: ExtensionBrowserApi | undefined;
declare const browser: ExtensionBrowserApi | undefined;
