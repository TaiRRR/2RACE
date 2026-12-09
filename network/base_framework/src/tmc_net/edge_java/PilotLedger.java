package PeersimSimulator.peersim.env.Util;

import PeersimSimulator.peersim.core.CommonState;
import java.io.*;


public final class PilotLedger {
    private static PrintWriter writer;
    public static synchronized void record(String event, String id, int source) {
        try {
            if (writer == null) {
                String path = System.getProperty("tmc.ledger");
                if (path == null) throw new IllegalStateException("tmc.ledger property required");
                writer = new PrintWriter(new BufferedWriter(new FileWriter(path, true)));
            }
            writer.printf("{\"event\":\"%s\",\"id\":\"%s\",\"source\":%d,\"time\":%d}%n",
                    event, id, source, CommonState.getTime());
            writer.flush();
        } catch (IOException e) { throw new RuntimeException(e); }
    }
}
