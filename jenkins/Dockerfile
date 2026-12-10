
# ==========================================================
# 1. IMAGE DE BASE : JENKINS LTS AVEC JAVA 21
# ==========================================================

FROM jenkins/jenkins:lts-jdk21


# ==========================================================
# 2. PASSER EN MODE ADMINISTRATEUR
# ==========================================================

# Les installations système nécessitent les droits root
USER root


# ==========================================================
# 3. INSTALLER PYTHON ET CURL
# ==========================================================

# Python : entraîner et tester le modèle ML
# curl : télécharger la clé GPG du dépôt Docker

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        python3 \
        python3-venv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*


# ==========================================================
# 4. INSTALLER LE CLIENT DOCKER (SANS LE MOTEUR DOCKER)
# ==========================================================

# Créer le dossier pour stocker les clés de sécurité
RUN install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/debian/gpg \
        -o /etc/apt/keyrings/docker.asc \
    && . /etc/os-release \
    && ARCH=$(dpkg --print-architecture) \
    && echo "deb [arch=$ARCH signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/debian $VERSION_CODENAME stable" \
        > /etc/apt/sources.list.d/docker.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends docker-ce-cli \
    && rm -rf /var/lib/apt/lists/*


# ==========================================================
# 5. INSTALLER LES PLUGINS JENKINS
# ==========================================================

# Copier la liste des plugins dans l'image Jenkins
# Un plugin par ligne dans plugins.txt

COPY plugins.txt /usr/share/jenkins/ref/plugins.txt

# Installer les plugins déclarés dans plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt


# ==========================================================
# 6. REVENIR À L'UTILISATEUR JENKINS
# ==========================================================

USER jenkins
